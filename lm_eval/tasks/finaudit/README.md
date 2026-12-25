# FinAudit-Benchmark

### Paper

Title: `FinAudit-Benchmark: Measuring Silent Failure Rates in Financial AI on Primary Regulatory Filings`

Preprint PDF: [https://finaudit.roberttolan.com/paper/finaudit_neurips.pdf](https://finaudit.roberttolan.com/paper/finaudit_neurips.pdf)

Homepage: [https://finaudit.roberttolan.com](https://finaudit.roberttolan.com)

Repository: [https://github.com/robertmtolan/FinAudit-Benchmark](https://github.com/robertmtolan/FinAudit-Benchmark)

Hugging Face Dataset: [https://huggingface.co/datasets/robertmtolan/FinAudit-Benchmark](https://huggingface.co/datasets/robertmtolan/FinAudit-Benchmark) (pinned revision `c2ba8046cca43242503cc9b0d5ede89f9e4ee345`)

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
