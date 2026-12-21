"""MIMIR membership inference tasks (Duan et al., COLM 2024).

Each document is either a member of the Pile training set or a non-member drawn
from the Pile test set. The model's rolling log-likelihood of the document gives
two attack scores, following the reference implementation
(https://github.com/iamgroot42/mimir):

* LOSS: the mean negative log-likelihood per token.
* zlib: LOSS divided by the size in bytes of the zlib-compressed document.

A lower score means "more likely a member". Each metric is the ROC AUC of
separating members from non-members with that score, so 0.5 is chance.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import zlib
from typing import Any


eval_logger = logging.getLogger(__name__)

DATASET_REPO = "iamgroot42/mimir"
# Head of the dataset repo when the task was added; pinned so the member and
# non-member files cannot change under a published score.
DATASET_REVISION = "02500d3b7cece0cb7628e939ba9fc93fdb6362ae"
SAMPLES_DIR = "cache_100_200_1000_512"

_MISSING_TOKENIZER = (
    "MIMIR scores are normalized per token, so the task needs the tokenizer of the "
    "model being evaluated. Pass it with `--model_args pretrained=...` (or "
    '`tokenizer=...`), or with `--metadata \'{"tokenizer": "..."}\'` when the model '
    "is given as an object. Without one, loss_auc and zlib_auc are NaN."
)
_NAME_A_TOKENIZER = (
    "Name a Hugging Face tokenizer for the evaluated model with `--metadata "
    '\'{"tokenizer": "..."}\'` or `tokenizer=...` in `--model_args` (add '
    "`trust_remote_code=True` there if the tokenizer needs it)."
)


@functools.lru_cache(maxsize=4)
def _tokenizer_from_name(name: str, revision: str, trust_remote_code: bool):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        name, revision=revision, trust_remote_code=trust_remote_code
    )


def _get_tokenizer(
    tokenizer=None,
    pretrained=None,
    model=None,
    revision=None,
    tokenizer_revision=None,
    trust_remote_code=False,
):
    """Return the evaluated model's tokenizer, or None if none is named.

    Model arguments are merged into the task metadata, so `tokenizer`, then
    `pretrained`, then `model` (the name API backends use) are tried in turn.
    As in HFLM, the tokenizer is loaded at the model's revision, or at
    `tokenizer_revision` when given (as vLLM does).
    """
    if tokenizer is not None and not isinstance(tokenizer, str):
        return tokenizer  # a tokenizer object passed through the Python API
    for name in (tokenizer, pretrained, model):
        if isinstance(name, str) and name:
            try:
                return _tokenizer_from_name(
                    name,
                    str(tokenizer_revision or revision or "main"),
                    bool(trust_remote_code),
                )
            except ImportError:
                raise  # a missing library: its own message says which
            except Exception as e:
                raise RuntimeError(
                    f"MIMIR could not load the tokenizer {name!r}: {e}. "
                    + _NAME_A_TOKENIZER
                ) from e
    return None


def _read_texts(repo: str, revision: str, filename: str) -> list[str]:
    from huggingface_hub import hf_hub_download

    try:
        from huggingface_hub.errors import GatedRepoError
    except ImportError:  # huggingface_hub < 0.23
        from huggingface_hub.utils import GatedRepoError

    try:
        path = hf_hub_download(
            repo_id=repo, filename=filename, repo_type="dataset", revision=revision
        )
    except GatedRepoError as e:
        raise RuntimeError(
            f"{repo} is gated: accept its terms at "
            f"https://huggingface.co/datasets/{repo} and log in with "
            "`hf auth login` (or set HF_TOKEN) before running the MIMIR tasks."
        ) from e
    with open(path, encoding="utf-8") as f:
        # Each line holds one JSON-encoded string.
        return [json.loads(line) for line in f if line.strip()]


def load_mimir(
    source: str,
    split: str | None = "ngram_13_0.8",
    dataset_repo: str = DATASET_REPO,
    dataset_revision: str = DATASET_REVISION,
    samples_dir: str = SAMPLES_DIR,
    tokenizer=None,
    pretrained=None,
    model=None,
    revision=None,
    tokenizer_revision=None,
    trust_remote_code=False,
    **kwargs: Any,
):
    """Build the test split for one MIMIR source.

    Members come from the dataset's `train/` files and non-members from `test/`,
    1,000 of each per source. They are interleaved (member, non-member, ...) so
    that `--limit` keeps both classes. `num_tokens` is the length of the document
    as the model's tokenizer encodes it for rolling log-likelihood (no special
    tokens), or -1 when no tokenizer is available.

    `revision`, `tokenizer_revision` and `trust_remote_code` are the model's
    arguments, used only to load its tokenizer; the dataset revision is
    `dataset_revision`.
    """
    import datasets

    name = f"{source}_{split}" if split else source
    members = _read_texts(
        dataset_repo, dataset_revision, f"{samples_dir}/train/{name}.jsonl"
    )
    nonmembers = _read_texts(
        dataset_repo, dataset_revision, f"{samples_dir}/test/{name}.jsonl"
    )

    rows: dict[str, list] = {"text": [], "label": [], "index": []}
    for i in range(max(len(members), len(nonmembers))):
        for label, texts in ((1, members), (0, nonmembers)):
            if i < len(texts):
                rows["text"].append(texts[i])
                rows["label"].append(label)
                rows["index"].append(i)

    tok = _get_tokenizer(
        tokenizer=tokenizer,
        pretrained=pretrained,
        model=model,
        revision=revision,
        tokenizer_revision=tokenizer_revision,
        trust_remote_code=trust_remote_code,
    )
    if tok is None:
        eval_logger.warning(_MISSING_TOKENIZER)
        rows["num_tokens"] = [-1] * len(rows["text"])
    else:
        encoded = tok(rows["text"], add_special_tokens=False)["input_ids"]
        rows["num_tokens"] = [len(ids) for ids in encoded]

    return datasets.DatasetDict({"test": datasets.Dataset.from_dict(rows)})


def process_results(doc: dict, results: list[float]) -> dict[str, tuple[int, float]]:
    (loglikelihood,) = results
    if doc["num_tokens"] > 0:
        loss = -loglikelihood / doc["num_tokens"]
    else:
        loss = float("nan")
    zlib_size = len(zlib.compress(doc["text"].encode("utf-8")))
    return {
        "loss_auc": (doc["label"], loss),
        "zlib_auc": (doc["label"], loss / zlib_size),
    }


def roc_auc(items: list[tuple[int, float]]) -> float:
    """ROC AUC of telling members (label 1) from non-members by attack score.

    Lower scores mean "member", so scores are negated, as in MIMIR's
    `get_roc_metrics`. NaN scores are dropped; the AUC is NaN when fewer than
    two classes remain.
    """
    from sklearn.metrics import roc_auc_score

    pairs = [(label, score) for label, score in items if not math.isnan(score)]
    if len({label for label, _ in pairs}) < 2:
        if not pairs:
            eval_logger.warning(_MISSING_TOKENIZER)
        return float("nan")
    labels, scores = zip(*pairs, strict=True)
    return float(roc_auc_score(labels, [-s for s in scores]))
