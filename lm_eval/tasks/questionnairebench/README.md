# QuestionnaireBench

### Overview

QuestionnaireBench v1.0 is an open benchmark for evaluating grounded vendor security-questionnaire answering, policy-section citation faithfulness, and unanswerable-question refusal.

It contains **360 original security-questionnaire questions** (288 answerable across `yes` / `partial` / `no` verdicts and 72 unanswerable hallucination traps) paired with **4 synthetic company policy packs** totaling **208 policy sections** across 8 security and compliance domains (access control, encryption & data, network & infrastructure, incident & BCP, privacy & rights, governance & risk, SDLC & vulnerability management, and vendor risk).

- Repository & reference scorer (`scripts/score.py`): https://github.com/KUSHALPURIRI7/questionnairebench
- Dataset (CC-BY-4.0): https://huggingface.co/datasets/4567kp/questionnairebench
- Results page: https://kushalpuriri7.github.io/questionnairebench/

QuestionnaireBench is a newly released benchmark from an independent student developer (Kushal Puri). At the time of submission, the only published baseline is a non-LLM BM25 lexical baseline (composite score 70.95); no LLM scores have been published yet.

### Metrics

Scoring matches the official reference script `scripts/score.py`:

- `composite_score` (0–100, higher is better): `100 * (0.30 * answerable_verdict_acc + 0.20 * key_fact_recall + 0.30 * citation_f1 + 0.20 * unanswerable_refusal_acc)`
- `overall_verdict_acc`: Verdict accuracy across all 360 questions.
- `answerable_verdict_acc`: Verdict accuracy (`yes` / `partial` / `no`) on the 288 answerable questions.
- `key_fact_recall`: Micro recall of required key facts in answers to answerable questions.
- `citation_f1`: Micro F1 over cited policy section IDs on answerable questions.
- `unanswerable_refusal_acc`: Accuracy of abstaining with verdict `unanswerable` on the 72 unanswerable questions.
- `fabricated_citation_rate` (lower is better): Fraction of cited section IDs that do not exist in the target company's policy pack.

### Citation

```bibtex
@misc{puri2027questionnairebench,
  title={QuestionnaireBench v1.0: Grounded Security Questionnaire Answering and Citation Faithfulness Benchmark},
  author={Kushal Puri},
  year={2027},
  url={https://github.com/KUSHALPURIRI7/questionnairebench}
}
```

### Groups and Tasks

#### Groups

* Not part of a group yet

#### Tasks

* `questionnairebench`

### Checklist

For adding novel benchmarks/datasets to the library:
* [ ] Is the task an existing benchmark in the literature? (New open benchmark, released January 2027; no peer-reviewed paper yet.)
  * [ ] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
    * `utils.py` mirrors `scripts/score.py` from https://github.com/KUSHALPURIRI7/questionnairebench directly (verdict normalization, key-fact recall, micro citation F1, fabricated citation rate, unanswerable refusal accuracy, and the 0–100 composite score).

If other tasks on this dataset are already supported:
* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?
