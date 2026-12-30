import pytest

from lm_eval.tasks.wikitext.preprocess_wikitext import process_results


@pytest.mark.parametrize("page", ["Two words", " Two\twords\n\n"])
def test_word_perplexity_excludes_boundary_whitespace(page):
    results = process_results({"page": page}, [-4.0])
    byte_count = len(page.encode("utf-8"))
    assert results["word_perplexity"] == (-4.0, 2)
    assert results["byte_perplexity"] == (-4.0, byte_count)
    assert results["bits_per_byte"] == (-4.0, byte_count)
