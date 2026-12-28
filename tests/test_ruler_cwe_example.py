"""Regression test for ruler_cwe dropping its one-shot example (#5080).

Offline: uses a whitespace stub tokenizer, so no model or tokenizer
downloads are needed. On the unpatched tree the first two assertions in
each sample fail because ``input`` never contains the built example.
"""

from types import SimpleNamespace

from lm_eval.tasks.ruler.cwe_utils import sys_word_pair_random


class _StubTokenizer:
    """Whitespace tokenizer: deterministic, no downloads."""

    def __call__(self, text):
        return SimpleNamespace(input_ids=text.split())


def test_cwe_prompt_contains_one_shot_example():
    samples = sys_word_pair_random(
        num_samples=2,
        max_seq_length=4096,
        tokenizer=_StubTokenizer(),
        incremental=10,
    )
    assert len(samples) == 2
    for sample in samples:
        # The shipped prompt begins with the built one-shot example
        # (fails pre-fix: the example only existed in this side field).
        assert sample["input"].startswith(sample["input_example"])
        # The question template therefore appears twice: once inside the
        # example, once for the real context (pre-fix: exactly once).
        assert (
            sample["input"].count(
                "Question: What are the 10 most common words in the above list?"
            )
            == 2
        )
        # Length accounting must cover the prompt actually sent.
        shipped = len(_StubTokenizer()(sample["input"]).input_ids)
        assert sample["length"] >= shipped + 120
        assert sample["length"] <= sample["max_length"]
