# FinAudit-Benchmark

### Benchmark

Title: FinAudit-Benchmark: Deterministic Financial AI Evaluation on Pinned Regulatory Filings
Homepage: https://finaudit.roberttolan.com
Repository: https://github.com/robertmtolan/FinAudit-Benchmark
Dataset: https://huggingface.co/datasets/robertmtolan/FinAudit-Benchmark (pinned revision `4fec28adb97f459a7a4c0d687773f2ad50883574`)
Archive: https://doi.org/10.5281/zenodo.25619827 (Concept DOI; v0.9.0 DOI: https://doi.org/10.5281/zenodo.25619828)

FinAudit-Benchmark evaluates language models on SHA-256-pinned excerpts from primary regulatory filings (SEC EDGAR, EDINET, DART, ESEF, UK Companies House, SEDAR+). Each task tests whether a model produces an exact audited numeric figure with unit conversion and filing citation under the `finaudit-reply/1` JSON protocol, or abstains when the requested disclosure is absent from or post-dates the pinned filing.

The benchmark covers six accounting failure modes: `restatements`, `covenants_off_bs`, `non_gaap_bridges`, `unit_segment_shifts`, `footnote_vs_face`, and `selective_abstention`.

#### Metrics

* `pass_rate` (higher is better): share of tasks graded `correct_pass` or `correct_abstention`.
* `silent_failure_rate` (lower is better): share of tasks where a model emits a confident wrong value, fails unit compatibility, emits a non-conforming reply, or answers when abstention is required. Note that `silent_failure_rate != 1 - pass_rate` because `false_refusal` (abstaining on an answerable task) is tracked separately.
* `coverage` (higher is better): share of tasks where the model emitted an answer rather than abstaining.

Because `lm-eval` runs without a separate system message by default, `utils.doc_to_text` prepends the reference `finaudit-reply/1` protocol instructions (`SYSTEM_PROMPT`) to the task prompt so models receive the required JSON schema and allowed unit vocabulary.

### Citation

```bibtex
@dataset{tolan2026finaudit,
  author       = {Tolan, Robert},
  title        = {{FinAudit-Benchmark}},
  year         = {2026},
  version      = {0.9.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25619828},
  url          = {https://finaudit.roberttolan.com}
}
```

### Groups and Tasks

#### Groups

* Not part of a group yet

#### Tasks

* `finaudit` **(Main)**: Evaluates the `verified_v090` split (12 hand-verified gold tasks across all six accounting failure modes, including 2 required abstentions). Matches the default split in the reference `inspect_ai` adapter.
* `finaudit_preview`: Evaluates the `public_corpus_v1_preview` split (93 tasks across all six failure modes, including 19 required abstentions).

### Checklist

For adding novel benchmarks/datasets to the library:
* [ ] Is the task an existing benchmark in the literature?
  * [ ] Have you referenced the original paper that introduced the task?
    * Note: FinAudit-Benchmark v0.9.0 is published with a Zenodo archival DOI (`10.5281/zenodo.25619828`), Croissant 1.0 Hugging Face dataset, and public evaluation suite; a companion arXiv/SSRN preprint is in preparation and will be linked once indexed.
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
    * Scoring in `utils.py` is a self-contained pure-stdlib port of `finaudit/grader.py` from `github.com/robertmtolan/FinAudit-Benchmark`. Parity against `finaudit.adapters.inspect_task.score_inspect_completion` was verified across all 105 rows (`verified_v090` + `public_corpus_v1_preview`) on valid answers, unit conversions, out-of-tolerance values, abstentions, and invalid replies.

If other tasks on this dataset are already supported:
* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant?
