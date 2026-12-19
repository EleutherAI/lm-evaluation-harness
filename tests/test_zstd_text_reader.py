import tempfile

import pytest


pytest.importorskip("jsonlines")
zstandard = pytest.importorskip("zstandard")

from lm_eval.decontamination.archiver import ZStdTextReader


@pytest.mark.parametrize(
    "filename", ["records.txt.zst", "records with spaces; 'quoted'.zst"]
)
def test_decompression_preserves_neighboring_files(tmp_path, filename):
    source = tmp_path / filename
    neighbor = tmp_path / filename[:-4]
    payload = "first\n世界\n".encode()
    source.write_bytes(zstandard.ZstdCompressor().compress(payload))
    neighbor.write_text("unrelated existing file\n", encoding="utf-8")

    assert list(ZStdTextReader(str(source)).read_tqdm()) == ["first", "世界"]
    assert neighbor.read_text(encoding="utf-8") == "unrelated existing file\n"
    assert source.is_file()


def test_decompression_reads_concatenated_frames(tmp_path):
    source = tmp_path / "frames.zst"
    compressor = zstandard.ZstdCompressor()
    source.write_bytes(compressor.compress(b"one\n") + compressor.compress(b"two\n"))

    assert list(ZStdTextReader(str(source)).read_tqdm()) == ["one", "two"]


def test_closing_reader_removes_only_temporary_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "records.zst"
    source.write_bytes(zstandard.ZstdCompressor().compress(b"one\ntwo\n"))
    before = set(tmp_path.iterdir())
    reader = ZStdTextReader(str(source)).read_tqdm()
    try:
        assert next(reader) == "one"
    finally:
        reader.close()

    assert set(tmp_path.iterdir()) == before


def test_corrupt_archive_does_not_fall_back_to_stale_neighbor(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "records.zst"
    source.write_bytes(b"not a compressed frame")
    neighbor = tmp_path / "records"
    neighbor.write_text("stale data\n", encoding="utf-8")
    before = set(tmp_path.iterdir())

    with pytest.raises(zstandard.ZstdError):
        list(ZStdTextReader(str(source)).read_tqdm())

    assert set(tmp_path.iterdir()) == before
    assert neighbor.read_text(encoding="utf-8") == "stale data\n"
