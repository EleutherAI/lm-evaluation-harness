import pytest


pytest.importorskip("jsonlines")
pytest.importorskip("zstandard")

from lm_eval.decontamination.archiver import TextReader


@pytest.mark.parametrize("method", ["read", "read_tqdm", "read_and_tell", "read_slow"])
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("first\nlast", ["first", "last"]),
        ("世界", ["世界"]),
        ("first\r\nlast\r\n", ["first", "last"]),
        ("trailing spaces  \nlast \t", ["trailing spaces  ", "last \t"]),
        ("\nlast\n", ["", "last"]),
    ],
)
def test_text_readers_preserve_complete_records(tmp_path, method, payload, expected):
    path = tmp_path / "records.txt"
    path.write_bytes(payload.encode("utf-8"))

    records = list(getattr(TextReader(path), method)())

    if method == "read_and_tell":
        assert sum(size for _, size in records) == len(payload.encode("utf-8"))
        records = [record for record, _ in records]
    assert records == expected
