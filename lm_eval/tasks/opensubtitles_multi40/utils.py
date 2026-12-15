import contextlib
import logging
import os

import datasets
from huggingface_hub import snapshot_download


eval_logger = logging.getLogger(__name__)

_LANG_CODE_TO_NAME = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "pt_BR": "Portuguese (Brazil)",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sr": "Serbian",
    "sv": "Swedish",
    "ta": "Tamil",
    "te": "Telugu",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh_CN": "Chinese (Simplified)",
    "zh_TW": "Chinese (Traditional)",
}

_META_COLUMNS = {
    "id",
    "movie_id",
    "segment_id",
    "doc_id",
    "line_number",
    "source",
    "timestamp_start",
    "timestamp_end",
    "speaker",
    "translation",
}

# In-process caches to avoid reloading the same dataset split for each subtask.
_DATASET_SPLIT_CACHE = {}
_LANGUAGES_CACHE = {}


@contextlib.contextmanager
def _quiet_progress_bars():
    """Hide `datasets` progress bars for per-direction filter/map calls.

    Every directed task runs a filter and a map, so a group run would print
    two progress bars per task. The previous global setting is restored.
    """
    from datasets.utils import (
        are_progress_bars_disabled,
        disable_progress_bars,
        enable_progress_bars,
    )

    was_disabled = are_progress_bars_disabled()
    disable_progress_bars()
    try:
        yield
    finally:
        if not was_disabled:
            enable_progress_bars()


def _safe_str(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _select_split(dataset_obj, split, dataset_ref):
    if isinstance(dataset_obj, datasets.DatasetDict):
        if split in dataset_obj:
            return dataset_obj[split]
        if len(dataset_obj) == 1:
            only_split = next(iter(dataset_obj.keys()))
            eval_logger.warning(
                "Requested split %s not found in %s. Falling back to only split %s.",
                split,
                dataset_ref,
                only_split,
            )
            return dataset_obj[only_split]
        raise ValueError(
            f"Split {split} not found in dataset. Available splits: {list(dataset_obj.keys())}"
        )

    if isinstance(dataset_obj, datasets.Dataset):
        eval_logger.warning(
            "Loaded a Dataset (not DatasetDict) from %s. Using it directly.",
            dataset_ref,
        )
        return dataset_obj

    raise TypeError(
        f"Unsupported dataset object type from {dataset_ref}: {type(dataset_obj)}"
    )


def _load_split(dataset_ref, split):
    ref = _safe_str(dataset_ref).strip()
    if not ref:
        raise ValueError("Empty dataset reference provided.")
    split_name = _safe_str(split).strip()
    cache_key = (ref, split_name)

    cached = _DATASET_SPLIT_CACHE.get(cache_key)
    if cached is not None:
        eval_logger.debug("Using cached dataset for %s (split=%s).", ref, split_name)
        return cached

    expanded_ref = os.path.expanduser(ref)
    if os.path.exists(expanded_ref):
        dataset_obj = datasets.load_from_disk(expanded_ref)
        selected = _select_split(dataset_obj, split_name, expanded_ref)
        _DATASET_SPLIT_CACHE[cache_key] = selected
        return selected

    if ref.startswith(("/", ".", "~")):
        raise ValueError(f"Local dataset path does not exist: {ref}")

    # HF dataset id. Try, in order: a save_to_disk snapshot, then the standard
    # load_dataset format (one split, then all splits).
    loaders = [
        (
            "snapshot_download + load_from_disk",
            lambda: datasets.load_from_disk(
                snapshot_download(repo_id=ref, repo_type="dataset")
            ),
        ),
        (
            f"load_dataset(split={split_name!r})",
            lambda: datasets.load_dataset(ref, split=split_name),
        ),
        ("load_dataset()", lambda: datasets.load_dataset(ref)),
    ]
    errors = []
    for name, loader in loaders:
        try:
            selected = _select_split(loader(), split_name, ref)
        # Any failure (missing files, wrong format, auth, network) means
        # "try the next loader"; all errors are reported below.
        except Exception as exc:  # noqa: BLE001
            errors.append(f"  {name}: {type(exc).__name__}: {exc}")
            continue
        _DATASET_SPLIT_CACHE[cache_key] = selected
        return selected

    raise ValueError(
        f"Failed to load dataset {ref!r} (split={split_name!r}). If it is a "
        "gated Hugging Face dataset, accept its terms on the Hub and run "
        "`hf auth login` or set HF_TOKEN. Attempts:\n" + "\n".join(errors)
    )


def _infer_languages(dataset):
    if "translation" in dataset.column_names:
        translation_feature = dataset.features.get("translation")
        if hasattr(translation_feature, "keys"):
            return sorted(translation_feature.keys())

        if len(dataset) == 0:
            raise ValueError(
                "Dataset is empty. Cannot infer language keys from translation."
            )

        first_translation = dataset[0].get("translation", {})
        if not isinstance(first_translation, dict) or not first_translation:
            raise ValueError(
                "Column translation exists but does not contain a non-empty dict."
            )
        return sorted(first_translation.keys())

    return sorted([col for col in dataset.column_names if col not in _META_COLUMNS])


def _lang_display_name(lang_code):
    code = _safe_str(lang_code)
    if code in _LANG_CODE_TO_NAME:
        return _LANG_CODE_TO_NAME[code]

    normalized = code.replace("-", "_")
    if normalized in _LANG_CODE_TO_NAME:
        return _LANG_CODE_TO_NAME[normalized]

    if "_" in normalized:
        base, variant = normalized.split("_", 1)
        if base in _LANG_CODE_TO_NAME:
            return f"{_LANG_CODE_TO_NAME[base]} ({variant})"

    return code


def _extract_pair(doc, src_lang, tgt_lang):
    if "translation" in doc and isinstance(doc["translation"], dict):
        src_text = _safe_str(doc["translation"].get(src_lang, ""))
        tgt_text = _safe_str(doc["translation"].get(tgt_lang, ""))
        return src_text, tgt_text

    src_text = _safe_str(doc.get(src_lang, ""))
    tgt_text = _safe_str(doc.get(tgt_lang, ""))
    return src_text, tgt_text


def load_opensubtitles_parallel(**kwargs):
    """
    Custom dataset loader for OpenSubtitles multi-aligned data.

    Expected kwargs (from metadata/dataset_kwargs):
      - dataset_dir: local save_to_disk path OR HF dataset id
      - split: split name to read from source dataset (default: devtest)
      - output_split: split name returned to harness (default: split)
      - src_lang: source language key (e.g. en)
      - tgt_lang: target language key (e.g. fi)
      - allow_empty: keep examples where src or tgt is empty (default: False)
      - max_samples: optional int to truncate dataset for quick debugging
    """
    dataset_ref = kwargs.get("dataset_dir") or kwargs.get("dataset_repo")
    if not dataset_ref:
        raise ValueError("dataset_dir must be provided in metadata or dataset_kwargs.")

    split = kwargs.get("split", "devtest")
    output_split = kwargs.get("output_split", split)
    src_lang = kwargs.get("src_lang")
    tgt_lang = kwargs.get("tgt_lang")
    allow_empty = bool(kwargs.get("allow_empty", False))
    max_samples = kwargs.get("max_samples")

    if not src_lang or not tgt_lang:
        raise ValueError("Both src_lang and tgt_lang must be provided.")

    dataset = _load_split(dataset_ref, split)
    split_name = _safe_str(split).strip()
    language_cache_key = (_safe_str(dataset_ref).strip(), split_name)
    languages = _LANGUAGES_CACHE.get(language_cache_key)
    if languages is None:
        languages = _infer_languages(dataset)
        _LANGUAGES_CACHE[language_cache_key] = languages

    missing = [lang for lang in (src_lang, tgt_lang) if lang not in languages]
    if missing:
        raise ValueError(
            f"Missing language(s) {missing} in dataset. Available languages: {languages}"
        )

    eval_logger.debug(
        "Loading OpenSubtitles translation direction %s -> %s from %s (split=%s)",
        src_lang,
        tgt_lang,
        dataset_ref,
        split,
    )

    def _has_valid_pair(doc):
        src_text, tgt_text = _extract_pair(doc, src_lang, tgt_lang)
        if allow_empty:
            return True
        return bool(src_text.strip()) and bool(tgt_text.strip())

    with _quiet_progress_bars():
        # keep_in_memory: each of the 1560 directions would otherwise write its
        # own cache file next to the downloaded dataset (about 1 GB in total).
        dataset = dataset.filter(_has_valid_pair, keep_in_memory=True)

    def _map_doc(doc):
        src_text, tgt_text = _extract_pair(doc, src_lang, tgt_lang)

        segment_raw = doc.get("segment_id", doc.get("line_number", -1))
        try:
            segment_id = int(segment_raw)
        except (TypeError, ValueError):
            segment_id = -1

        return {
            "id": _safe_str(doc.get("id", "")),
            "movie_id": _safe_str(doc.get("movie_id", doc.get("doc_id", ""))),
            "segment_id": segment_id,
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "src_lang_name": _lang_display_name(src_lang),
            "tgt_lang_name": _lang_display_name(tgt_lang),
            "src": src_text,
            "tgt": tgt_text,
        }

    with _quiet_progress_bars():
        dataset = dataset.map(
            _map_doc, remove_columns=dataset.column_names, keep_in_memory=True
        )

    if max_samples is not None:
        max_samples = int(max_samples)
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    eval_logger.debug(
        "OpenSubtitles %s -> %s: %d segments.",
        src_lang,
        tgt_lang,
        len(dataset),
    )

    return {output_split: dataset}


def doc_to_text(doc):
    """Default prompt. Override `doc_to_text` in a task YAML to customize it."""
    src_lang_name = doc.get("src_lang_name") or _lang_display_name(
        doc.get("src_lang", "")
    )
    tgt_lang_name = doc.get("tgt_lang_name") or _lang_display_name(
        doc.get("tgt_lang", "")
    )
    return "Translate the following sentence from {} to {}:\n{}\nTranslation:\n".format(
        src_lang_name, tgt_lang_name, doc["src"]
    )


def doc_to_target(doc):
    return doc["tgt"]


# ---------------------------------------------------------------------------
# Output post-processing
# ---------------------------------------------------------------------------

_THINK_START = "<think>"
_THINK_END = "</think>"


def _clean_translation(text):
    """Extract the translation from a raw model generation.

    Reasoning handling (the answer is whatever the model writes first):

    * `</think>` with no `<think>` before it: reasoning was opened by the chat
      template inside the prompt. The answer starts after the first `</think>`.
    * Generation starts with `<think>`: the model opened reasoning itself. The
      answer starts after the matching `</think>`; if reasoning never closed
      (e.g. it hit `max_gen_toks`), there is no answer and "" is returned.
    * Otherwise the answer comes first. A `<think>` appearing later is
      continuation text written after the answer and is discarded.

    Generation is not stopped at newlines (that would cut reasoning models off
    right after `<think>`), so finally the first non-empty line is returned,
    which drops notes or continued dialogue after the translation.

    Limitation: if the template opened reasoning in the prompt and the model
    never reaches `</think>`, the output is indistinguishable from a plain
    answer and its first line (part of the reasoning) is scored.
    """
    text = _safe_str(text)
    open_idx = text.find(_THINK_START)
    close_idx = text.find(_THINK_END)

    if close_idx != -1 and (open_idx == -1 or open_idx > close_idx):
        text = text[close_idx + len(_THINK_END) :]
    elif text.lstrip().startswith(_THINK_START):
        if close_idx == -1:
            return ""
        text = text[close_idx + len(_THINK_END) :]

    # Drop any further reasoning block the model starts after its answer.
    next_open = text.find(_THINK_START)
    if next_open != -1:
        text = text[:next_open]

    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def extract_translation(resps, docs):
    """Custom filter: apply `_clean_translation` to every response."""
    return [[_clean_translation(r) for r in resp] for resp in resps]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

# sacrebleu's default `13a` tokenizer splits on whitespace and punctuation, so
# it treats an unsegmented Chinese sentence as one or two "words" and BLEU
# collapses towards zero. Use the matching sacrebleu tokenizer for such targets.
_BLEU_TOKENIZER_BY_LANG = {
    "zh": "zh",
}
_DEFAULT_BLEU_TOKENIZER = "13a"


def bleu_tokenizer_for(lang_code):
    base = _safe_str(lang_code).replace("-", "_").split("_", 1)[0].lower()
    return _BLEU_TOKENIZER_BY_LANG.get(base, _DEFAULT_BLEU_TOKENIZER)


def process_results(doc, results):
    pred = results[0] if results else ""
    # Without a `take_first` filter each result is a list of repeats.
    if isinstance(pred, (list, tuple)):
        pred = pred[0] if pred else ""
    pred = _safe_str(pred)
    ref = doc_to_target(doc)
    return {
        "bleu": (ref, pred, bleu_tokenizer_for(doc.get("tgt_lang", ""))),
        "chrf": (ref, pred),
    }


def agg_bleu(items):
    """Corpus BLEU with a tokenizer chosen by the target language."""
    import sacrebleu

    refs = [item[0] for item in items]
    preds = [item[1] for item in items]
    tokenizers = {item[2] for item in items}
    if len(tokenizers) != 1:
        raise ValueError(
            f"Expected one BLEU tokenizer per task, got {sorted(tokenizers)}."
        )
    return sacrebleu.corpus_bleu(preds, [refs], tokenize=tokenizers.pop()).score
