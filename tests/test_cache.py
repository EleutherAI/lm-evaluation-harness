import os

import pytest
from datasets import Dataset, DatasetDict

from lm_eval.api.task import ConfigurableTask
from lm_eval.caching import cache
from lm_eval.evaluator import evaluate
from lm_eval.models.dummy import DummyLM


class ChatTemplateLM(DummyLM):
    def __init__(self, enable_thinking=None, chat_template_args=None):
        super().__init__()
        self.enable_thinking = enable_thinking
        self.chat_template_args = chat_template_args or {}
        self.render_count = 0

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        self.render_count += 1
        effort = self.chat_template_args.get("reasoning_effort")
        return f"{self.enable_thinking} {effort} {chat_history[-1]['content']}"


@pytest.fixture
def evaluate_cached_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))
    dataset = DatasetDict({"test": Dataset.from_dict({"text": ["question"]})})

    def run(lm, *, apply_chat_template=True, cache_requests=True):
        task = ConfigurableTask(
            config={
                "task": "request_cache_test",
                "custom_dataset": lambda **_: dataset,
                "test_split": "test",
                "num_fewshot": 0,
                "output_type": "generate_until",
                "doc_to_text": "text",
                "doc_to_target": "{{ 'lol' }}",
            }
        )
        evaluate(
            lm=lm,
            task_dict={"tasks": {task.task_name: task}, "groups": {}},
            apply_chat_template=apply_chat_template,
            cache_requests=cache_requests,
            bootstrap_iters=0,
            log_samples=False,
        )
        return task.instances[0].arguments[0]

    return run


@pytest.mark.parametrize(
    ("first_options", "second_options", "first_prompt", "second_prompt"),
    [
        (
            {"enable_thinking": True},
            {"enable_thinking": False},
            "True None question",
            "False None question",
        ),
        (
            {"chat_template_args": {"reasoning_effort": "low"}},
            {"chat_template_args": {"reasoning_effort": "high"}},
            "None low question",
            "None high question",
        ),
    ],
)
def test_request_cache_separates_chat_template_options(
    evaluate_cached_prompt, first_options, second_options, first_prompt, second_prompt
):
    first = ChatTemplateLM(**first_options)
    second = ChatTemplateLM(**second_options)
    repeated = ChatTemplateLM(**first_options)

    assert evaluate_cached_prompt(first) == first_prompt
    assert evaluate_cached_prompt(second) == second_prompt
    assert evaluate_cached_prompt(repeated) == first_prompt
    assert (first.render_count, second.render_count, repeated.render_count) == (1, 1, 0)


def test_request_cache_keeps_legacy_key_without_a_chat_template(
    evaluate_cached_prompt, tmp_path
):
    first = ChatTemplateLM(enable_thinking=True)
    second = ChatTemplateLM(enable_thinking=False)

    assert evaluate_cached_prompt(first, apply_chat_template=False) == "question"
    assert evaluate_cached_prompt(second, apply_chat_template=False) == "question"
    assert first.render_count == second.render_count == 0
    assert len(list(tmp_path.glob("requests-*"))) == 1


def test_chat_template_defaults_do_not_reuse_legacy_requests(
    evaluate_cached_prompt, monkeypatch
):
    legacy = DummyLM()
    monkeypatch.setattr(
        legacy, "apply_chat_template", lambda *_, **__: "True None question"
    )
    assert evaluate_cached_prompt(legacy) == "True None question"

    model = ChatTemplateLM()
    assert evaluate_cached_prompt(model) == "None None question"
    assert model.render_count == 1


def test_unserializable_template_options_skip_request_caching(
    evaluate_cached_prompt, tmp_path
):
    def option_values():
        yield "value"

    model = ChatTemplateLM(chat_template_args={"custom_option": option_values()})

    assert evaluate_cached_prompt(model, cache_requests=False) == "None None question"
    assert evaluate_cached_prompt(model) == "None None question"
    assert evaluate_cached_prompt(model) == "None None question"
    assert model.render_count == 3
    assert not list(tmp_path.glob("requests-*"))


def test_save_to_cache_creates_missing_parent_directories(tmp_path, monkeypatch):
    nested_cache = tmp_path / "missing-parent" / "cache"
    monkeypatch.setattr(cache, "PATH", str(nested_cache))

    cache.save_to_cache("nested-key", {"ok": True})

    assert nested_cache.is_dir()
    assert cache.load_from_cache("nested-key", cache=True) == {"ok": True}


def test_long_cache_keys_are_hashed_below_filesystem_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    long_model_name = "tokenizer" + "very-long-model-name/" * 30
    cache_key = f"requests-mmlu-5shot-rank0-world_size1-chat_template-{long_model_name}"

    cache.save_to_cache(cache_key, {"ok": True})

    cache_files = os.listdir(tmp_path)
    assert len(cache_files) == 1
    assert len(cache_files[0].encode("utf-8")) <= cache.MAX_CACHE_FILENAME_BYTES
    assert cache.load_from_cache(cache_key, cache=True) == {"ok": True}


def test_short_cache_keys_keep_readable_name(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    cache_key = "requests-sciq-0shot-rank0-world_size1-tokenizergpt2"
    cache.save_to_cache(cache_key, ["cached"])

    cache_files = os.listdir(tmp_path)
    assert cache_files == [f"{cache_key}{cache.FILE_SUFFIX}"]
    assert cache.load_from_cache(cache_key, cache=True) == ["cached"]


def test_delete_cache_is_idempotent_when_directory_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path / "never-created"))

    cache.delete_cache()

    assert not (tmp_path / "never-created").exists()


def test_delete_cache_raises_when_path_is_a_regular_file(tmp_path, monkeypatch):
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("data")
    monkeypatch.setattr(cache, "PATH", str(file_path))

    try:
        cache.delete_cache()
    except NotADirectoryError:
        pass
    else:
        pytest.fail("expected NotADirectoryError when PATH is a regular file")


def test_delete_cache_removes_only_own_suffix_files(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", str(tmp_path))

    cache.save_to_cache("requests-task-key", {"ok": True})
    (tmp_path / "unrelated.txt").write_text("keep me")

    cache.delete_cache()

    assert (tmp_path / "unrelated.txt").exists()
    assert os.listdir(tmp_path) == ["unrelated.txt"]
