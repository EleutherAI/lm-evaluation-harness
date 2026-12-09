import pytest

from lm_eval.decontamination.janitor import Janitor


@pytest.mark.parametrize(
    "contaminant, source",
    [
        ("alpha beta", "before alpha ! beta after"),
        ("ALPHA BETA", "before alpha -- [] beta after"),
        ("café noir", "before café , noir after"),
    ],
)
def test_punctuation_only_tokens_do_not_hide_contamination(contaminant, source):
    janitor = Janitor(ngram_n=2, window_to_remove=0, minimum_slice_length=0)
    janitor.register_contaminant_python(contaminant)
    assert janitor.clean_python(source) == ["before ", " after"]


def test_attached_punctuation_keeps_original_removal_bounds():
    janitor = Janitor(ngram_n=2, window_to_remove=0, minimum_slice_length=0)
    janitor.register_contaminant_python("alpha beta")
    assert janitor.clean_python("before alpha, beta! after") == ["before ", " after"]


def test_deleted_whitespace_joins_tokens_before_ngram_matching():
    janitor = Janitor(
        ngram_n=2, window_to_remove=0, minimum_slice_length=0, delete_chars=" "
    )
    janitor.register_contaminant_python("alpha beta\tgamma")
    assert janitor.clean_python("before\talpha beta\tgamma\tafter") == [
        "before\t",
        "\tafter",
    ]


def test_deleted_whitespace_does_not_create_extra_token_boundaries():
    janitor = Janitor(
        ngram_n=2, window_to_remove=0, minimum_slice_length=0, delete_chars=" "
    )
    janitor.register_contaminant_python("alpha\tbeta")
    assert janitor.clean_python("alpha beta") == ["alpha beta"]


def test_punctuation_is_retained_when_not_configured_for_deletion():
    janitor = Janitor(
        ngram_n=2, window_to_remove=0, minimum_slice_length=0, delete_chars=""
    )
    janitor.register_contaminant_python("alpha beta")
    source = "before alpha - beta after"
    assert janitor.clean_python(source) == [source]
