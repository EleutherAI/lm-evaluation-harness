import json
import math
import random
import zlib

import huggingface_hub
import pytest
from sklearn.metrics import auc, roc_curve

from lm_eval import simple_evaluate
from lm_eval.api.model import LM
from lm_eval.tasks import TaskManager
from lm_eval.tasks.mimir import utils


MEMBERS = ["member one", "member two", "member three"]
NONMEMBERS = ["non-member one", "non-member two"]


class WordTokenizer:
    """Counts whitespace-separated words, so token counts are easy to check."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, add_special_tokens=True):
        self.calls.append(add_special_tokens)
        return {"input_ids": [list(range(len(t.split()))) for t in texts]}


@pytest.fixture
def fake_hub(monkeypatch):
    """Serve MIMIR files from memory and record every download."""
    requests = []

    def read_texts(repo, revision, filename):
        requests.append((repo, revision, filename))
        return MEMBERS if "/train/" in filename else NONMEMBERS

    monkeypatch.setattr(utils, "_read_texts", read_texts)
    return requests


def test_load_interleaves_members_and_nonmembers(fake_hub):
    ds = utils.load_mimir("github", tokenizer=WordTokenizer())["test"]

    assert ds["label"] == [1, 0, 1, 0, 1]
    assert ds["index"] == [0, 0, 1, 1, 2]
    assert ds["text"] == [
        "member one",
        "non-member one",
        "member two",
        "non-member two",
        "member three",
    ]
    # the first two documents already hold both classes, so --limit 2 is scorable
    assert set(ds["label"][:2]) == {0, 1}


def test_load_reads_the_pinned_member_and_nonmember_files(fake_hub):
    utils.load_mimir("wikipedia_(en)", tokenizer=WordTokenizer())
    assert fake_hub == [
        (
            utils.DATASET_REPO,
            utils.DATASET_REVISION,
            "cache_100_200_1000_512/train/wikipedia_(en)_ngram_13_0.8.jsonl",
        ),
        (
            utils.DATASET_REPO,
            utils.DATASET_REVISION,
            "cache_100_200_1000_512/test/wikipedia_(en)_ngram_13_0.8.jsonl",
        ),
    ]


def test_load_without_split_suffix(fake_hub):
    utils.load_mimir("temporal_wiki", split=None, tokenizer=WordTokenizer())
    assert [f for _, _, f in fake_hub] == [
        "cache_100_200_1000_512/train/temporal_wiki.jsonl",
        "cache_100_200_1000_512/test/temporal_wiki.jsonl",
    ]


def test_model_revision_does_not_change_the_dataset_revision(fake_hub, monkeypatch):
    """The model's `revision` loads its tokenizer and never the dataset."""
    seen = {}

    def tokenizer_from_name(name, revision, trust_remote_code):
        seen.update(name=name, revision=revision, trust=trust_remote_code)
        return WordTokenizer()

    monkeypatch.setattr(utils, "_tokenizer_from_name", tokenizer_from_name)
    utils.load_mimir(
        "github",
        pretrained="EleutherAI/pythia-160m-deduped",
        revision="step100000",
        trust_remote_code=True,
        version=1.0,
    )

    assert seen == {
        "name": "EleutherAI/pythia-160m-deduped",
        "revision": "step100000",
        "trust": True,
    }
    assert {rev for _, rev, _ in fake_hub} == {utils.DATASET_REVISION}


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"tokenizer": "tok", "pretrained": "model", "model": "api"}, "tok"),
        ({"pretrained": "model", "model": "api"}, "model"),
        ({"model": "api"}, "api"),
    ],
)
def test_tokenizer_resolution_order(monkeypatch, kwargs, expected):
    monkeypatch.setattr(
        utils, "_tokenizer_from_name", lambda name, revision, trust: name
    )
    assert utils._get_tokenizer(**kwargs) == expected


def test_tokenizer_revision_wins_over_revision(monkeypatch):
    monkeypatch.setattr(
        utils, "_tokenizer_from_name", lambda name, revision, trust: revision
    )
    assert utils._get_tokenizer(pretrained="m", revision="a") == "a"
    assert (
        utils._get_tokenizer(pretrained="m", revision="a", tokenizer_revision="b")
        == "b"
    )


def test_tokenizer_that_does_not_load_names_the_fix(monkeypatch):
    def fail(name, revision, trust):
        raise OSError(f"{name} is not a valid model identifier")

    monkeypatch.setattr(utils, "_tokenizer_from_name", fail)
    with pytest.raises(RuntimeError, match="could not load the tokenizer 'my-alias'"):
        utils._get_tokenizer(model="my-alias")


def test_missing_library_error_is_kept(monkeypatch):
    def fail(name, revision, trust):
        raise ImportError("this tokenizer needs sentencepiece")

    monkeypatch.setattr(utils, "_tokenizer_from_name", fail)
    with pytest.raises(ImportError, match="sentencepiece"):
        utils._get_tokenizer(pretrained="some/model")


def test_token_counts_skip_special_tokens(fake_hub):
    tok = WordTokenizer()
    ds = utils.load_mimir("github", tokenizer=tok)["test"]
    assert ds["num_tokens"] == [2, 2, 2, 2, 2]
    assert tok.calls == [False]


def test_load_without_tokenizer_marks_counts_missing(fake_hub):
    ds = utils.load_mimir("github", version=1.0)["test"]
    assert set(ds["num_tokens"]) == {-1}


def test_process_results_scores():
    doc = {"text": "member one", "label": 1, "num_tokens": 4}
    out = utils.process_results(doc, [-10.0])
    loss = 10.0 / 4
    assert out["loss_auc"] == (1, loss)
    assert out["zlib_auc"] == (1, loss / len(zlib.compress(b"member one")))


def test_process_results_without_token_count_is_nan():
    out = utils.process_results({"text": "x", "label": 0, "num_tokens": -1}, [-3.0])
    assert math.isnan(out["loss_auc"][1])
    assert math.isnan(out["zlib_auc"][1])


def test_roc_auc_lower_score_means_member():
    assert utils.roc_auc([(1, 1.0), (1, 2.0), (0, 3.0), (0, 4.0)]) == 1.0
    assert utils.roc_auc([(1, 3.0), (1, 4.0), (0, 1.0), (0, 2.0)]) == 0.0
    assert utils.roc_auc([(1, 2.0), (0, 2.0)]) == 0.5


def test_roc_auc_matches_reference_formula():
    """MIMIR: members labelled 1, scores negated, sklearn roc_curve then auc."""
    rng = random.Random(0)
    items = [(1, rng.gauss(2.0, 1.0)) for _ in range(300)]
    items += [(0, rng.gauss(2.3, 1.0)) for _ in range(300)]
    false_pos, true_pos, _ = roc_curve(
        [lab for lab, _ in items], [-s for _, s in items]
    )
    assert utils.roc_auc(items) == pytest.approx(auc(false_pos, true_pos), abs=1e-12)


def test_roc_auc_ignores_nan_and_needs_both_classes():
    assert utils.roc_auc([(1, 1.0), (0, 2.0), (0, float("nan"))]) == 1.0
    assert math.isnan(utils.roc_auc([(1, 1.0), (1, 2.0)]))
    assert math.isnan(utils.roc_auc([(1, float("nan")), (0, float("nan"))]))


def test_tasks_and_group_are_registered():
    tm = TaskManager()
    names = {
        "mimir",
        "mimir_wikipedia",
        "mimir_github",
        "mimir_pile_cc",
        "mimir_pubmed_central",
        "mimir_arxiv",
        "mimir_dm_mathematics",
        "mimir_hackernews",
        "mimir_temporal_wiki",
    }
    assert names <= set(tm.all_tasks)


class FixedLM(LM):
    """Scores members at -1 per word and every other document at -2 per word."""

    def __init__(self):
        super().__init__()
        self.documents = []

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        out = []
        for request in requests:
            (text,) = request.args
            self.documents.append(text)
            out.append(-len(text.split()) * (1.0 if "member" in text else 2.0))
        return out

    def loglikelihood(self, requests, disable_tqdm=False):
        raise NotImplementedError

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError


def test_end_to_end_through_the_harness(tmp_path, monkeypatch):
    """Build the tasks from their YAML and score them, with the files served locally.

    The YAML loader imports utils.py as its own module, so the download itself is
    patched rather than `utils._read_texts`.
    """
    files = {
        "train": [f"member text {i}" for i in range(4)] + ['["member", "list"]'],
        "test": [f"held-out text {i}" for i in range(4)],
    }

    def fake_download(repo_id, filename, repo_type=None, revision=None, **kwargs):
        assert (repo_id, revision) == (utils.DATASET_REPO, utils.DATASET_REVISION)
        split = "train" if "/train/" in filename else "test"
        path = tmp_path / split / filename.rsplit("/", 1)[-1]
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(t) + "\n" for t in files[split]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    lm = FixedLM()
    out = simple_evaluate(
        model=lm,
        tasks=["mimir", "mimir_temporal_wiki"],
        task_manager=TaskManager(metadata={"tokenizer": WordTokenizer()}),
    )

    results = out["results"]
    for name in ("mimir", "mimir_github", "mimir_temporal_wiki"):
        assert results[name]["loss_auc,none"] == 1.0
        assert results[name]["zlib_auc,none"] == 1.0
    # 8 tasks of 9 documents each, every one passed to the model as the raw text.
    assert len(lm.documents) == 8 * 9
    assert lm.documents.count('["member", "list"]') == 8
