from io import StringIO
from pathlib import Path

import pytest
from tqdm import tqdm


pytest.importorskip("tqdm_multiprocess")
pytest.importorskip("jsonlines")
pytest.importorskip("zstandard")


@pytest.mark.parametrize("move_output", [False, True])
def test_sorted_bucket_uses_current_reader_and_counts_utf8_bytes(tmp_path, move_output):
    from scripts.clean_training_data.process_sorted_buckets import process_bucket

    bucket = tmp_path / "ngrams_0.bkt.txt.sorted"
    records = [
        f"{ngram} {i}\n" for ngram in ("alpha beta", "café noir") for i in range(11)
    ]
    records += ["café noir 10\n"]  # Duplicate document IDs must not inflate the count.
    records += [f"gamma delta {i}\n" for i in range(10)]
    bucket.write_text("".join(records), encoding="utf-8")
    processed = tmp_path / "processed"
    processed.mkdir()
    destination = tmp_path / "destination"
    if move_output:
        destination.mkdir()
    bars = []

    def progress_factory(**kwargs):
        bar = tqdm(**kwargs, file=StringIO())
        bars.append(bar)
        return bar

    with tqdm(total=1, file=StringIO()) as global_progress:
        process_bucket(
            str(bucket),
            str(processed),
            str(destination) if move_output else "",
            progress_factory,
            global_progress,
        )
        assert global_progress.n == 1

    output = (destination if move_output else tmp_path) / (bucket.name + ".processed")
    assert output.read_text(encoding="utf-8") == "alpha beta 11\ncafé noir 11\n"
    assert (processed / "ngram_bucket_processing_0.done").exists()
    assert bars[0].n == bucket.stat().st_size
    bars[0].close()


def test_completed_bucket_is_not_reprocessed(tmp_path):
    from scripts.clean_training_data.process_sorted_buckets import process_bucket

    (tmp_path / "ngram_bucket_processing_7.done").touch()
    missing_input = tmp_path / "ngrams_7.bkt.txt.sorted"
    process_bucket(str(missing_input), str(tmp_path), "", None, None)
    assert not Path(str(missing_input) + ".processed").exists()
