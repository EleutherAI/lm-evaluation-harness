import pytest

from lm_eval.decontamination.janitor import Janitor


@pytest.mark.parametrize(
    ("text", "contaminant", "expected"),
    [
        ("keep bad middle bad finish", "bad", ["keep ", " middle ", " finish"]),
        ("keep 污染 middle 污染 finish", "污染", ["keep ", " middle ", " finish"]),
        ("bad middle bad", "bad", [" middle "]),
        ("keep bad finish", "bad", ["keep ", " finish"]),
        ("clean text", "bad", ["clean text"]),
    ],
)
def test_cleaning_excludes_each_contaminated_span(text, contaminant, expected):
    janitor = Janitor(ngram_n=1, window_to_remove=0, minimum_slice_length=0)
    janitor.register_contaminant_python(contaminant)

    assert janitor.clean_python(text) == expected


def test_removal_windows_do_not_reintroduce_their_last_character():
    janitor = Janitor(ngram_n=1, window_to_remove=1, minimum_slice_length=0)
    janitor.register_contaminant_python("bad")

    assert janitor.clean_python("keep bad middle bad finish") == [
        "keep",
        "middle",
        "finish",
    ]


def test_cutoff_still_discards_excessively_contaminated_documents():
    janitor = Janitor(
        ngram_n=1, window_to_remove=0, minimum_slice_length=0, too_dirty_cutoff=1
    )
    janitor.register_contaminant_python("bad")

    assert janitor.clean_python("keep bad middle bad finish") == []


def test_tail_at_minimum_length_is_preserved():
    janitor = Janitor(ngram_n=1, window_to_remove=0, minimum_slice_length=5)
    janitor.register_contaminant_python("bad")

    assert janitor.clean_python("bad tail") == [" tail"]
