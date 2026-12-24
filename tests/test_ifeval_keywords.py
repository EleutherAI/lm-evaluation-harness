import pytest


pytest.importorskip("langdetect")
pytest.importorskip("nltk")

from lm_eval.tasks.ifeval import instructions


def _contains(keywords, text):
    checker = instructions.KeywordChecker("keywords:existence")
    checker.build_description(keywords=keywords)
    return checker.check_following(text)


def _frequency(keyword, frequency, relation, text):
    checker = instructions.KeywordFrequencyChecker("keywords:frequency")
    checker.build_description(keyword=keyword, frequency=frequency, relation=relation)
    return checker.check_following(text)


@pytest.mark.parametrize(
    "keywords, text, expected",
    [
        # a keyword inside a longer word is not the word
        (["cat", "art"], "The category of the start.", False),
        (["cat"], "my cats", True),
        (["box"], "two boxes", True),
        (["cat"], "CAT!", True),
        (["art"], "an art-deco lamp", True),
        (["cat"], "the cat's toy", True),
        (["ice cream"], "Ice cream!", True),
        (["c++"], "I like C++.", True),
        (["c++"], "written in C++17", True),
        (["#ai"], "Use#AI daily", True),
        (["class"], "two classes", True),
        (["fox"], "three foxes", True),
        (["bus"], "a buss", False),  # codespell:ignore buss
        (["synonyms"], "synonymses", False),
        (["news"], "newses", False),
        (["skills"], "her skills", True),
        (["42"], "42s", False),
        (["42"], "the answer is 42.", True),
        (["café"], "cafe\u0301", True),
        (["cafe\u0301"], "caféine", False),
        (["house"], "houses", True),
        (["house"], "housees", False),
        (["story"], "two stories", True),
        (["story"], "storys", False),  # codespell:ignore storys
        (["toy"], "toys", True),
        (["café"], "CAFÉS", True),
        # underscores are markdown emphasis, not part of the word
        (["story"], "My _story_ begins", True),
        (["story"], "My __story__ begins", True),
        (["story"], "two _stories_", True),
        (["story"], "a _history_ book", False),
    ],
)
def test_keyword_existence_matches_whole_words(keywords, text, expected):
    assert _contains(keywords, text) is expected


@pytest.mark.parametrize(
    "keyword, frequency, relation, text, expected",
    [
        ("art", 2, "less than", "I love art. The start.", True),
        ("story", 2, "at least", "history and more history", False),
        ("cat", 2, "at least", "cat and cats", True),
        ("synonyms", 2, "at least", "synonymses synonymses", False),
        ("cat", 2, "at least", "_cat_ and __cats__", True),
    ],
)
def test_keyword_frequency_counts_whole_words(
    keyword, frequency, relation, text, expected
):
    assert _frequency(keyword, frequency, relation, text) is expected
