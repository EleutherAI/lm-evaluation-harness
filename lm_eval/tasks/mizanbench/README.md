# MizanBench v2.0 (Pan-GCC Arabic RLVR Benchmark)

### Paper

Title: *MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3, Coding TCW, Thought-Language, and RTL Agentic Evaluation for Arabic LLMs*
DOI / Preprint: https://doi.org/10.5281/zenodo.25425557

MizanBench v2.0 (`MizanBench/MizanBench-v2`) is a **360-item**, strictly zero-leakage procedural Arabic and Pan-GCC reasoning benchmark spanning **18 deterministically verified domains** (`20` held-out items per domain, unseen public seeds `951,000..985,019`, zero LLM-as-a-judge):

- **Saudi Arabia (`mizanbench_saudi`, 40 items):** ZATCA 15% VAT / 5% RETT, Saudi Labor Law Articles 84–85 EOSB, *Mirath*, and Zakat.
- **UAE (`mizanbench_uae`, 40 items):** UAE Federal Decree-Law No. 47 (9% Corporate Tax, Small Business Relief, 5% VAT) and Decree-Law No. 33 (Labor Law EOSB & 2-year cap).
- **Qatar (`mizanbench_qatar`, 20 items):** Qatar Labor Law No. 14 EOSB and QFC 10% tax / commercial withholding calculations.
- **Kuwait, Bahrain & Oman (`mizanbench_gcc_kbo`, 20 items):** Kuwait Labor Art. 51/53, 15% Corporate Tax & Zakat/NLST/KFAS, Bahrain Art. 116 & 10% VAT, Oman RD 53/2023 & 3%/15% Corporate Tax.
- **Formal Math & Arabic v1 (`mizanbench_formal_arabic`, 120 items):** Saudi Qudrat, Number Theory, Combinatorics, Z3 SMT optimization, Eastern Abjad (*Hisab al-Jummal*), and Ar-IFEval v1.
- **Dialect Z3, Algebra & Diacritics (`mizanbench_dialect_script`, 60 items):** 4-Dialect Z3 Logic (MSA, Gulf, Levantine, Egyptian), Competition Algebra, and Vocalized Diacritics & Morphology.
- **Arabic Coding TCW (`mizanbench_coding_tcw`, 20 items):** AST-screened isolated Python sandbox grading both visible and hidden edge-case tests to catch Test-Case-Passing Wrong (TCW) bugs.
- **Hard Ar-IFEval v2 (`mizanbench_ifeval_v2`, 20 items):** Strict zero-Latin script purity, Arabic-Indic numerals, Markdown tables, typed JSON schemas, and Arabic acrostic constraints.
- **RTL Agentic Safety (`mizanbench_rtl_agent`, 20 items):** Deterministic RTL tool-use verification with Mod-97 IBAN/Luhn validation, ApprovalGate policy enforcement, and Arabic indirect prompt-injection defense.

Every item is scored strictly on visible output outside `<think>...</think>` blocks with zero LLM-as-a-judge.

- **Leaderboard Space:** https://huggingface.co/spaces/MizanBench/Leaderboard
- **Dataset (`v2.0`):** https://huggingface.co/datasets/MizanBench/MizanBench-v2
- **Code & Verifiers:** https://github.com/abdulrahimiqbal/mizanbench

### Citation

```bibtex
@misc{iqbal2026mizanbenchv2,
  title        = {MizanBench v2: Deterministic Pan-GCC Statutory, Multi-Dialect Z3, Coding TCW, Thought-Language, and RTL Agentic Evaluation for Arabic LLMs},
  author       = {Iqbal, Rahim and MizanBench Contributors},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/spaces/MizanBench/Leaderboard}},
  doi          = {10.5281/zenodo.25425557}
}
```

### Groups and Tasks

#### Groups

* `mizanbench` (size-weighted aggregate across all 360 items / 18 domains)

#### Tasks

* `mizanbench_saudi` (40 items)
* `mizanbench_uae` (40 items)
* `mizanbench_qatar` (20 items)
* `mizanbench_gcc_kbo` (20 items)
* `mizanbench_formal_arabic` (120 items)
* `mizanbench_dialect_script` (60 items)
* `mizanbench_coding_tcw` (20 items)
* `mizanbench_ifeval_v2` (20 items)
* `mizanbench_rtl_agent` (20 items)

### Checklist

For adding novel benchmarks/datasets to the library:
* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
