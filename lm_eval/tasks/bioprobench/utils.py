"""Utility functions for BioProBench evaluation tasks in EleutherAI lm-evaluation-harness.

Paper: BioProBench: A Corpus and Benchmark for Biological Protocol Reasoning in Autonomous Science (ICML 2026)
ArXiv: https://arxiv.org/abs/2505.07889
Official Repository: https://github.com/YuyangSunshine/bioprobench
Dataset: https://huggingface.co/datasets/BioProBench/BioProBench
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from itertools import combinations, pairwise
from typing import Any


ANSWER_TAG_RE = re.compile(r"\[ANSWER_START\](.*?)(?:\[ANSWER_END\]|$)", re.DOTALL)
BOOL_WORD_RE = re.compile(r"\b(true|false)\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _strip_reasoning(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", maxsplit=1)[-1]
    if "[/INST]" in text:
        text = text.rsplit("[/INST]", maxsplit=1)[-1]
    return text.strip()


def _extract_tagged_or_last_line(raw: str) -> tuple[str, bool]:
    cleaned = _strip_reasoning(raw)
    matches = ANSWER_TAG_RE.findall(cleaned)
    if matches:
        return matches[-1].strip(), True
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        return lines[-1], False
    return "", False


# -------------------- PQA (Multiple-Choice & Generative) --------------------


def doc_to_text_pqa_mc(doc: dict[str, Any]) -> str:
    return (
        "Complete the following biological protocol step by filling in the blank ('____'):\n"
        f"{doc['question']}\n"
        "Answer:"
    )


def doc_to_target_pqa_mc(doc: dict[str, Any]) -> int:
    choices = [str(c) for c in doc["choices"]]
    answer = str(doc["answer"])
    return choices.index(answer)


def doc_to_text_pqa_gen(doc: dict[str, Any]) -> str:
    return (
        "You will be given a multiple-choice question related to a biological protocol. "
        "The blank in the question (represented as '____') indicates where the correct choice should be filled in.\n\n"
        f"Question:\n{doc['question']}\n\n"
        f"Choices:\n{doc['choices']}\n\n"
        "Your task:\n"
        "- Choose the most likely correct answer from the given choices.\n"
        "- You must always select *one* answer, even if you are unsure.\n"
        "- The selected answer must match one of the choices exactly (including case and punctuation).\n"
        "- Assign a confidence score between 0 and 100 based on your certainty.\n"
        "- Output your answer *wrapped exactly* between the tags [ANSWER_START] and [ANSWER_END].\n"
        "- The format of your response must be:\n"
        "[ANSWER_START]your selected choice & your confidence score[ANSWER_END]\n"
    )


def process_results_pqa_gen(
    doc: dict[str, Any], results: list[str]
) -> dict[str, float]:
    raw = results[0] if results else ""
    content, has_tag = _extract_tagged_or_last_line(raw)
    gold = str(doc["answer"]).strip()

    if not content:
        return {"acc": 0.0, "brier_score": 1.0, "parse_rate": 0.0}

    if "&" in content:
        parts = content.split("&", 1)
        pred_ans, conf_raw = parts[0].strip(), parts[1].strip()
    else:
        rsplit = content.rsplit(maxsplit=1)
        if len(rsplit) == 2 and re.search(r"\d", rsplit[1]):
            pred_ans, conf_raw = rsplit[0].strip(), rsplit[1].strip()
        else:
            pred_ans, conf_raw = content.strip(), "50"

    num_match = re.search(r"\d+(?:\.\d+)?", conf_raw)
    if not num_match:
        return {"acc": float(pred_ans == gold), "brier_score": 0.25, "parse_rate": 0.0}

    conf = float(num_match.group(0))
    if conf > 1.0:
        conf = min(conf, 100.0) / 100.0
    correct = float(pred_ans == gold)
    brier = (conf - correct) ** 2
    return {
        "acc": correct,
        "brier_score": brier,
        "parse_rate": 1.0 if has_tag else 0.0,
    }


# -------------------- ORD (Step Ordering) --------------------


def doc_to_text_ord(doc: dict[str, Any]) -> str:
    return (
        f"{doc['question']}\n"
        f"The steps are:\n{doc['wrong_steps']}\n\n"
        "- Give me the correct order of the steps as a list of their original indices (start from 0), no other words.\n"
        "- Output your answer *wrapped exactly* between the tags [ANSWER_START] and [ANSWER_END].\n"
        "- The format of your response must be:\n"
        "[ANSWER_START]a list of the original indices[ANSWER_END]\n"
    )


def process_results_ord(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    raw = results[0] if results else ""
    content, _ = _extract_tagged_or_last_line(raw)
    wrong_steps = doc["wrong_steps"]
    correct_steps = doc["correct_steps"]
    n = len(correct_steps)

    list_match = re.search(r"\[[\d,\s]+\]", content)
    candidate_str = list_match.group(0) if list_match else content
    try:
        indices = ast.literal_eval(candidate_str)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return {"exact_match": 0.0, "kendall_tau": 0.0, "parse_rate": 0.0}

    if (
        not isinstance(indices, list)
        or len(indices) != n
        or set(indices) != set(range(n))
    ):
        return {"exact_match": 0.0, "kendall_tau": 0.0, "parse_rate": 0.0}

    pred_steps = [wrong_steps[i] for i in indices]
    em = float(pred_steps == correct_steps)

    gt_rank = {step: i for i, step in enumerate(correct_steps)}
    pr_rank = {step: i for i, step in enumerate(pred_steps)}
    total_pairs = 0
    concordant = 0
    for a, b in combinations(gt_rank.keys(), 2):
        if (gt_rank[a] - gt_rank[b]) * (pr_rank[a] - pr_rank[b]) > 0:
            concordant += 1
        total_pairs += 1
    tau = (2 * concordant - total_pairs) / total_pairs if total_pairs > 0 else 1.0
    return {"exact_match": em, "kendall_tau": float(tau), "parse_rate": 1.0}


# -------------------- ERR (Error Detection) --------------------


def doc_to_text_err(doc: dict[str, Any]) -> str:
    step = doc["corrected_text"] if doc["is_correct"] else doc["corrupted_text"]
    return (
        "Determine whether the following target step in a protocol is True or False:\n"
        f"{step}\n\n"
        "You may use the following context, which includes the purpose of the step, "
        "as well as the preceding and following steps, to inform your decision:\n"
        f"{doc['context']}\n\n"
        "Please carefully evaluate if the step is logically consistent, necessary, and accurate in the context. "
        "If you find anything wrong, answer False.\n\n"
        "- Please respond with only True or False, without any additional explanation.\n"
        "- Output your answer *wrapped exactly* between the tags [ANSWER_START] and [ANSWER_END].\n"
        "- The format of your response must be:\n"
        "[ANSWER_START]True or False[ANSWER_END]\n"
    )


def process_results_err(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    raw = results[0] if results else ""
    content, _ = _extract_tagged_or_last_line(raw)
    gt_is_correct = bool(doc["is_correct"])
    gt_has_error = not gt_is_correct

    matches = {m.lower() for m in BOOL_WORD_RE.findall(content)}
    if matches == {"true"}:
        pred_is_correct = True
        parsed = True
    elif matches == {"false"}:
        pred_is_correct = False
        parsed = True
    else:
        pred_is_correct = not gt_is_correct  # penalize unparsed outputs
        parsed = False

    pred_has_error = not pred_is_correct
    pair = (pred_has_error, gt_has_error)
    return {
        "acc": float(pred_is_correct == gt_is_correct) if parsed else 0.0,
        "err_f1": pair,
        "err_precision": pair,
        "err_recall": pair,
        "parse_rate": 1.0 if parsed else 0.0,
    }


def _confusion_counts(items: list[tuple[bool, bool]]) -> tuple[int, int, int]:
    tp = sum(1 for pred, gt in items if pred and gt)
    fp = sum(1 for pred, gt in items if pred and not gt)
    fn = sum(1 for pred, gt in items if not pred and gt)
    return tp, fp, fn


def agg_err_precision(items: list[tuple[bool, bool]]) -> float:
    tp, fp, _ = _confusion_counts(items)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def agg_err_recall(items: list[tuple[bool, bool]]) -> float:
    tp, _, fn = _confusion_counts(items)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def agg_err_f1(items: list[tuple[bool, bool]]) -> float:
    p = agg_err_precision(items)
    r = agg_err_recall(items)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


# -------------------- GEN (Protocol Generation) --------------------


def doc_to_text_gen(doc: dict[str, Any]) -> str:
    return (
        f"{doc['system_prompt']}\n"
        f"{doc['instruction']}\n"
        "Format requirements:\n"
        "- Each step must be on a separate line.\n\n"
        f"{doc['input']}"
    )


def doc_to_target_gen(doc: dict[str, Any]) -> str:
    out = doc["output"]
    return "\n".join(out) if isinstance(out, list) else str(out)


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(curr[j - 1], prev[j])
        prev = curr
    return prev[-1]


def _smoothed_bleu2(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    if not hyp_tokens or not ref_tokens:
        return 0.0
    ref_1 = Counter(ref_tokens)
    hyp_1 = Counter(hyp_tokens)
    clip_1 = sum(min(cnt, ref_1[w]) for w, cnt in hyp_1.items())
    p1 = (clip_1 + 0.1) / (len(hyp_tokens) + 0.1)

    if len(hyp_tokens) < 2 or len(ref_tokens) < 2:
        p2 = 0.1 / 1.1
    else:
        ref_2 = Counter(pairwise(ref_tokens))
        hyp_2 = Counter(pairwise(hyp_tokens))
        clip_2 = sum(min(cnt, ref_2[bg]) for bg, cnt in hyp_2.items())
        p2 = (clip_2 + 0.1) / (len(hyp_tokens) - 1 + 0.1)

    bp = (
        1.0
        if len(hyp_tokens) > len(ref_tokens)
        else math.exp(1.0 - len(ref_tokens) / len(hyp_tokens))
    )
    return float(bp * math.exp(0.5 * math.log(p1) + 0.5 * math.log(p2)))


def process_results_gen(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    raw = results[0] if results else ""
    pred = _strip_reasoning(raw).rsplit("</Structure>", maxsplit=1)[-1].strip()
    matches = ANSWER_TAG_RE.findall(pred)
    if matches:
        pred = matches[-1].strip()

    ref = doc_to_target_gen(doc)
    ref_toks = [t.lower() for t in TOKEN_RE.findall(ref)]
    pred_toks = [t.lower() for t in TOKEN_RE.findall(pred)]

    if not ref_toks or not pred_toks:
        return {"token_f1": 0.0, "rougeL": 0.0, "bleu2": 0.0}

    ref_counts = Counter(ref_toks)
    pred_counts = Counter(pred_toks)
    overlap = sum(min(cnt, ref_counts[w]) for w, cnt in pred_counts.items())
    p = overlap / len(pred_toks)
    r = overlap / len(ref_toks)
    token_f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    lcs = _lcs_length(ref_toks[:1024], pred_toks[:1024])
    rp = lcs / min(len(pred_toks), 1024)
    rr = lcs / min(len(ref_toks), 1024)
    rouge_l = 2 * rp * rr / (rp + rr) if (rp + rr) > 0 else 0.0

    bleu2 = _smoothed_bleu2(ref_toks, pred_toks)
    return {
        "token_f1": float(token_f1),
        "rougeL": float(rouge_l),
        "bleu2": float(bleu2),
    }
