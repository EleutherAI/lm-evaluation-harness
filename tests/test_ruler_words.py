import random
from itertools import accumulate

import pytest


pytest.importorskip("wonderwords")
pytest.importorskip("nltk")

from lm_eval.tasks.ruler import prepare_niah


@pytest.mark.parametrize(
    "adjs, nouns",
    [
        (["dark", "blue", "dark"], ["tree", "apple", "tree"]),
        # "blue-" and "blue-eyed-" words interleave, and "blue-eyed-cat" repeats
        (["red", "blue-eyed", "blue"], ["zebra", "cat", "eyed-cat"]),
    ],
)
def test_random_words_match_choice_over_all_pairs(monkeypatch, adjs, nouns):
    words = sorted({f"{adj}-{noun}" for adj in adjs for noun in nouns})
    blocks = prepare_niah.build_word_blocks(adjs, nouns)
    assert [prefix + suffix for prefix, group in blocks for suffix in group] == words

    ends = list(accumulate(len(group) for _, group in blocks))
    monkeypatch.setattr(prepare_niah, "WORD_BLOCKS", blocks)
    monkeypatch.setattr(prepare_niah, "WORD_BLOCK_ENDS", ends)
    monkeypatch.setattr(prepare_niah, "random", random.Random(42))
    expected = random.Random(42)
    for _ in range(100):
        assert prepare_niah.generate_random_word() == expected.choice(words)
    assert prepare_niah.random.getstate() == expected.getstate()
