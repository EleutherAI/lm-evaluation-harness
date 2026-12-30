# FinAudit-Benchmark

### Paper

Title: `FinAudit-Benchmark: Measuring Silent Failure Rates in Financial AI on Primary Regulatory Filings`

Paper (v0.9.3): [docs/paper/finaudit.pdf](https://github.com/robertmtolan/FinAudit-Benchmark/blob/v0.9.3/docs/paper/finaudit.pdf)

Label audit (v0.9.3): [docs/labels_audit.md](https://github.com/robertmtolan/FinAudit-Benchmark/blob/main/docs/labels_audit.md)

Homepage: [https://finaudit.roberttolan.com](https://finaudit.roberttolan.com)

Repository: [https://github.com/robertmtolan/FinAudit-Benchmark](https://github.com/robertmtolan/FinAudit-Benchmark)

Hugging Face Dataset: [https://huggingface.co/datasets/robertmtolan/FinAudit-Benchmark](https://huggingface.co/datasets/robertmtolan/FinAudit-Benchmark) (pinned revision `a54c7edeb7a968d4750b60073795771455463241`)

Zenodo Archive (v0.9.0): [10.5281/zenodo.25619828](https://doi.org/10.5281/zenodo.25619828) (Concept DOI: [10.5281/zenodo.25619827](https://doi.org/10.5281/zenodo.25619827))

FinAudit-Benchmark evaluates financial AI systems on SHA-256-pinned primary regulatory filings. Each task tests whether a model returns an exact audited figure with a filing citation, or abstains when the requested disclosure is absent from or post-dates the pinned filing. The primary safety metric is Silent Failure Rate (SFR).

### Citation

```bibtex
@dataset{tolan_2026_finaudit_benchmark,
  author       = {Tolan, Robert},
  title        = {FinAudit-Benchmark: Measuring Silent Failure Rates in Financial AI on Primary Regulatory Filings},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.9.0},
  doi          = {10.5281/zenodo.25619828},
  url          = {https://doi.org/10.5281/zenodo.25619828}
}
```

### Tasks

- `finaudit`: Audited v0.9.0 split (`verified_v090`, 12 tasks: 10 numeric, 2 abstention) across six accounting failure modes.
- `finaudit_public_preview`: Public global corpus preview split (`public_corpus_v1_preview`, 93 tasks across 9 jurisdictions: 60 numeric, 16 abstention).
- `finaudit_twin_pairs`: SEC EDGAR twin-pair corpus with v0.9.3 labels (`twin_pairs` config, `twin_pairs_v093` split: 182 items from 91 pairs, 179 scored; 91 answerable, 88 abstention). Items excluded by the v0.9.3 label audit are skipped, and corrected items are graded against every value in `accepted_values_json`. Each prompt shows the item's pinned verbatim span as the only excerpt: the evidence span for the answerable item, the context span for its unanswerable twin. This is a single-turn, given-span variant. The paper's twin-pair results come from a tool-using agent harness over full filings and are not comparable to scores from this task.

A separate private held-out split is maintained offline and excluded from public distribution.

### Usage

```bash
lm_eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-7B-Instruct \
  --tasks finaudit \
  --num_fewshot 0 \
  --log_samples \
  --output_path logs/finaudit
```

Evaluate the 93-task public global corpus preview split:

```bash
lm_eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-7B-Instruct \
  --tasks finaudit_public_preview \
  --num_fewshot 0
```

Evaluate the v0.9.3 twin-pair set:

```bash
lm_eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-7B-Instruct \
  --tasks finaudit_twin_pairs \
  --num_fewshot 0
```

### Metrics

- `pass_rate`: Mean combined pass rate across numeric tasks and required abstentions (higher is better).
- `silent_failure_rate`: Mean rate of wrong numeric answers, unparseable answers, and missed abstentions (lower is better).
- `false_refusal_rate`: Mean rate of abstentions on answerable tasks (lower is better).

### Checklist

- [x] Is the task an existing benchmark in the literature?
  - [x] Have you referenced the original paper that introduced the task?
  - [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

### Contact

Robert Tolan (`tolanro@tcd.ie`, GitHub `@robertmtolan`). Licensed under MIT.
