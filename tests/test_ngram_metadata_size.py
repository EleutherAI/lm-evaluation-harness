import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


pytest.importorskip("tqdm_multiprocess")
pytest.importorskip("jsonlines")
zstandard = pytest.importorskip("zstandard")

from lm_eval.decontamination.decontaminate import get_train_overlap


@pytest.mark.parametrize("ngram_size", [1, 2, 13])
def test_generator_metadata_matches_requested_size_and_overlap_consumer(
    tmp_path, monkeypatch, ngram_size
):
    if shutil.which("zstd") is None:
        pytest.skip("overlap reader requires zstd")
    pile = tmp_path / "pile"
    pile.mkdir()
    document = " ".join(f"word{i}" for i in range(15))
    (pile / "part.jsonl.zst").write_bytes(
        zstandard.ZstdCompressor().compress(
            (json.dumps({"text": document}) + "\n").encode()
        )
    )
    (tmp_path / "pile_statistics.json").write_text(
        json.dumps({"Document Count": 1, "File Start Offsets": [0]})
    )
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/clean_training_data/generate_13_grams.py"
    )
    output = tmp_path / "generated"
    completed = subprocess.run(  # noqa: S603 - fixed local script and temporary data
        [
            sys.executable,
            str(script),
            "--working_directory",
            str(output),
            "--n_value",
            str(ngram_size),
            "--bucket_count",
            "1",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONHASHSEED": "0"},
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    metadata = json.loads((output / "info.json").read_text())
    assert metadata["ngram_size"] == ngram_size, completed.stdout
    lines = (output / "output/ngrams_0.bkt.txt").read_text().splitlines()
    assert len(lines) == 16 - ngram_size
    assert all(len(line.rsplit(" ", 1)[0].split()) == ngram_size for line in lines)

    # Exercise the public consumer using the metadata and records just generated.
    (output / "ngrams_0.sorted.zst").write_bytes(
        zstandard.ZstdCompressor().compress(("\n".join(sorted(lines)) + "\n").encode())
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/task").mkdir(parents=True)
    assert get_train_overlap({("task", "test"): [document]}, str(output), 1) == {
        "task": {0}
    }
