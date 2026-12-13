# Workgrade · Changing instructions

Can a model pick the approval that is still in force, compute the amount and choose the right action? A shop needs 39 more gaskets, sold in bags of ten. An answer that selects the right approval but orders three bags loses that order's point.

[Technical report](https://github.com/WorkgradeAI/workgrade-benchmarks/tree/report-2026-12-v1.0/reports/2026-12) · [Study](https://workgrade.org/research/) · [Dataset](https://huggingface.co/datasets/Cryptojim/workgrade-record-changes/viewer/prompts/test) · [Reference grader](https://github.com/WorkgradeAI/workgrade-benchmarks/blob/311e36aee327bb4b09cf4da14cd0347bf5135d0a/integrations/harbor/verify.py)

## Task

`workgrade_record_changes` is a zero-shot text generation task. Each of five prompts bundles the same 15 fictional jobs. The rows provide one applicable record, a full history, a reversed history, revised effective dates and approval exceptions. With a missing or withdrawn approval, the correct response may be to ask for help. The task sends only the prompt to the model.

```sh
lm-eval run --model dummy --tasks workgrade_record_changes --batch_size 1
```

This smoke test returns zero. For a model evaluation, replace the dummy backend with the selected model and record the backend, model revision, chat template, reasoning settings and output budget. The task defaults to greedy decoding and 4,096 generated tokens. Do not add tools or few-shot examples when comparing this variant.

## Metric

`work_order_accuracy` averages five fractions, each with 15 jobs. A job counts only when the record, integer amount (or null) and action match together. A missing or incorrect row loses that job. Malformed JSON, unknown job IDs or duplicate keys invalidate the batch. One outer Markdown code fence is accepted.

A complete run grades 75 decisions on 15 recurring jobs. The original study sent the full history twice more to test repeatability and treated absent calls as ungraded. This task evaluates the five distinct prompt texts once. It cannot estimate agreement over repeats. The separate file-based Harbor tasks and Workgrade Wave 1 use different protocols.

## Verify against the publication

From the harness root, download the [signed study snapshot](https://github.com/WorkgradeAI/workgrade-benchmarks/raw/311e36aee327bb4b09cf4da14cd0347bf5135d0a/studies/record-changes/context-study.json) as `context-study.json`. This checks the snapshot digest and compares every individual grade.

```python
import hashlib
import json
from pathlib import Path

from lm_eval.tasks.workgrade.utils import grade_orders

raw = Path("context-study.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "59074911d702286c33230977a3bf5c3c958a6ebc88eb5381af7c6aa88dc014ef"
study = json.loads(raw)
calls = graded = correct = 0
for call in study["calls"]:
    if not call["grades"]:
        continue
    condition = call["variant"]
    if condition in ("repeat2", "repeat3"):
        condition = "history"
    key = {t["skill"]: t["versions"][condition]["expected"] for t in study["tasks"]}
    actual = grade_orders(call["answer"], key)
    assert actual == {g["skill"]: g["passed"] for g in call["grades"]}
    calls += 1
    graded += len(actual)
    correct += sum(actual.values())
assert (calls, graded, correct) == (205, 3075, 2786)
```

## Task validity

- [x] Public benchmark with an author-published technical report and reference implementation. The report has not been peer reviewed.
- [x] Checked all returned answers against the individual published grades, including nine invalid JSON replies. Five missing calls are absent from this comparison.
- [x] Single variant. The default task uses the five distinct source prompts and holds out their answer keys. The original provider settings can differ.

## Citation

```bibtex
@techreport{workgrade2026records,
  author = {{Workgrade Benchmarks by Utlyze}},
  title = {When the records change},
  institution = {Utlyze},
  year = {2026},
  url = {https://github.com/WorkgradeAI/workgrade-benchmarks/tree/report-2026-12-v1.0/reports/2026-12}
}
```
