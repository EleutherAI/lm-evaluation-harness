# MizanBench v1.1 (Pan-GCC Arabic RLVR Benchmark)

### Paper

Title: *Thinking in Arabic: Measuring Cross-Lingual CoT Leakage and Eliminating Sovereign GCC Reasoning Failures with MizanBench*
DOI / Preprint: https://doi.org/10.5281/zenodo.25425557

MizanBench v1.1 (`MizanBench/ArabRLVR-Test`) is a 220-item, zero-leakage procedural Arabic and Pan-GCC statutory reasoning benchmark spanning 11 deterministically verified domains (`20` held-out items per domain, unseen seeds `>= 900,000`):

- **Saudi Arabia (`mizanbench_saudi`, 40 items):** ZATCA 15% VAT / 5% RETT, Saudi Labor Law Articles 84–85 EOSB, *Mirath*, and Zakat.
- **UAE (`mizanbench_uae`, 40 items):** UAE Federal Decree-Law No. 47 (9% Corporate Tax, Small Business Relief, 5% VAT) and Decree-Law No. 33 (Labor Law EOSB & 2-year cap).
- **Qatar (`mizanbench_qatar`, 20 items):** Qatar Labor Law No. 14 EOSB and QFC 10% tax / commercial calculations.
- **Formal & Arabic Script (`mizanbench_formal_arabic`, 120 items):** Saudi Qudrat, Number Theory, Combinatorics, Z3 SMT optimization, Eastern Abjad (*Hisab al-Jummal*) orthography, and deterministic multi-constraint Arabic IFEval.

Every item is scored strictly on visible output outside `<think>...</think>` blocks using exact zero-float rational arithmetic (`fractions.Fraction`) or deterministic Arabic constraint checks with zero LLM-as-a-judge.

Homepage & Live Leaderboard: https://huggingface.co/spaces/MizanBench/Leaderboard
Dataset: https://huggingface.co/datasets/MizanBench/ArabRLVR-Test
Code & Verifiers: https://github.com/abdulrahimiqbal/mizanbench

### Citation

```bibtex
@misc{iqbal2026mizanbench,
  title        = {Thinking in Arabic: Measuring Cross-Lingual CoT Leakage and Eliminating Sovereign GCC Reasoning Failures with MizanBench},
  author       = {Iqbal, Rahim},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.25425557},
  url          = {https://doi.org/10.5281/zenodo.25425557}
}
```

### Groups and Tasks

#### Groups

* `mizanbench` (weighted aggregate across all 220 items / 4 jurisdiction splits)

#### Tasks

* `mizanbench_saudi`
* `mizanbench_uae`
* `mizanbench_qatar`
* `mizanbench_formal_arabic`

### Checklist

For adding novel benchmarks/datasets to the library:
* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
