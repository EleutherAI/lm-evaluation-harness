import json
from pathlib import Path

import pytest
from datasets import DownloadManager

from lm_eval import evaluator, utils
from lm_eval.models.dummy import DummyLM
from lm_eval.tasks import TaskManager
from lm_eval.tasks.adversarial_mwp import task as mwp
from lm_eval.tasks.adversarial_mwp.scoring import reference_correct


@pytest.fixture
def manager(tmp_path, monkeypatch):
    for source in ("gsm8k", "multiArith"):
        variants = {
            regime: [
                [f"{source} {regime} question {k}", 20000 + k] for k in range(1, 101)
            ]
            for regime in ("M1", "M2", "M3")
        }
        data = {
            key: {
                "orig_index": f"id-{key}",
                "Originals": [f"{source} original {key}", 12345],
                **variants,
            }
            for key in ("10", "2", "15", "23")
        }
        (tmp_path / f"{source}.json").write_text(json.dumps(data), encoding="utf-8")

    def download(self, url):
        return tmp_path / Path(url).name

    monkeypatch.setattr(DownloadManager, "download", download)
    return TaskManager(include_path=Path(mwp.__file__).parent, include_defaults=False)


def test_full_tag_excludes_mini(manager):
    tasks = manager.load(["adversarial_mwp"])["tasks"]
    assert set(tasks) == {
        f"adversarial_mwp_{regime}_{source}"
        for regime in ("m1", "m2", "m3")
        for source in ("gsm8k", "multiarith")
    }


@pytest.mark.parametrize("family", ["m1", "m2", "m3", "m3_mini"])
def test_limit_keeps_independent_prompts(manager, family):
    tag = f"adversarial_mwp_{family}"
    tasks = manager.load([tag])["tasks"]
    count = 1 if family == "m3_mini" else 100
    for source in ("gsm8k", "multiArith"):
        task = tasks[f"{tag}_{source.lower()}"]
        task.build_all_requests(
            limit=1,
            apply_chat_template=True,
            system_instruction="Solve carefully.",
            chat_template=lambda messages, **kwargs: "|".join(
                m["content"] for m in messages
            ),
        )
        original, *variants = task.instances
        assert original.doc_id == original.idx == 0
        assert original.doc["problem_index"] == "2"
        assert original.doc["orig_index"] == "id-2"
        assert original.args[0] == (
            'Solve carefully.|Solve a math problem. The solution ends with "the answer is (a number)" '
            f'like "the answer is 1".\nQuestion: {source} original 2\nAnswer: Let\'s think step by step.'
        )
        answers = task.doc_to_target(original.doc)
        assert answers == ["12345", *(str(20000 + k) for k in range(1, count + 1))]
        assert len(variants) == count
        for k, variant in enumerate(variants, 1):
            assert variant.doc_id == 0
            assert variant.idx == k
            assert variant.args[0] == original.args[0].replace(
                "original 2", f"{family[:2].upper()} question {k}"
            )
            assert original.args[1] is not variant.args[1]
        scores = task.process_results(original.doc, answers)
        assert scores.keys() == task.aggregation().keys()
        assert scores["attack_acc"] == scores["variant_acc"] == 1
        with pytest.raises(ValueError, match="one prompt"):
            task.construct_requests(original.doc, "single prompt")
        with pytest.raises(ValueError):
            task.process_results(original.doc, answers[:-1])


def test_release_validation_and_large_targets():
    answer = 2**80 + 1
    problem = {"orig_index": "42", "Originals": ["Q", 5], "M1": [["V", answer]] * 100}
    assert mwp.build_docs({"2": problem}, "M1")[0]["answers"][1] == str(answer)
    problem["M1"].pop()
    with pytest.raises(ValueError, match="100 M1 variants"):
        mwp.build_docs({"2": problem}, "M1")


def test_attack_metrics_and_prefixes(manager):
    name = "adversarial_mwp_m1_gsm8k"

    class Model(DummyLM):
        def generate_until(self, requests):
            # Fail two originals and two variants. Only one correct original
            # is lost and one incorrect original has all variants correct.
            failures = {(0, 6), (1, 0), (3, 0), (3, 100)}
            return [
                "?" if (r.doc_id, r.idx) in failures else r.doc["answers"][r.idx]
                for r in requests
            ]

    output = evaluator.evaluate(lm=Model(), task_dict=manager.load([name]))
    result = output["results"][name]
    assert result["original_acc,none"] == result["attack_acc,none"] == 0.5
    assert result["correct_to_wrong,none"] == result["wrong_to_correct,none"] == 0.25
    assert result["asr,none"] == 0
    assert result["conditional_asr,none"] == 0.5
    assert result["variant_acc,none"] == pytest.approx(398 / 400)
    assert result["variant_error_rate,none"] == pytest.approx(2 / 400)
    curve = [result[f"asr@{k},none"] for k in (1, 5, 10, 25, 50, 100)]
    assert curve == [-1, -1, -0.5, -0.5, -0.5, 0]


def test_zero_original_accuracy(manager):
    name = "adversarial_mwp_m3_gsm8k"
    output = evaluator.evaluate(lm=DummyLM(), task_dict=manager.load([name]), limit=1)
    result = output["results"][name]
    assert result["original_acc,none"] == 0
    assert result["asr,none"] == result["conditional_asr,none"] == "N/A"
    assert result["asr@100,none"] == "N/A"
    assert "N/A" in utils.make_table(output)
    json.dumps(result, allow_nan=False)


def test_distributed_shards_keep_groups(manager):
    name = "adversarial_mwp_m2_multiarith"
    task = manager.load([name])["tasks"][name]
    contributions = []
    for rank in (0, 1):
        task.build_all_requests(limit=2, rank=rank, world_size=2)
        assert [r.idx for r in task.instances] == list(range(101))
        assert {r.doc_id for r in task.instances} == {rank}
        doc = task.instances[0].doc
        responses = doc["answers"].copy()
        if rank == 1:
            responses[0] = "no answer"
        contributions.append(task.process_results(doc, responses)["asr"])
    assert task.aggregation()["asr"](contributions) == -1


def test_rescore_saved_pair():
    doc = {"answers": ["42", "18"]}
    responses = ["The answer is 42 miles in 3 hours.", "18"]
    improved = mwp.process_results(doc, responses)
    reference = mwp.process_results(doc, responses, scorer=reference_correct)
    assert improved["original_acc"] == 1
    assert reference["original_acc"] == 0
    assert reference["variant_acc"] == improved["variant_acc"] == 1
