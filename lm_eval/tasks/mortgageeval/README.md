# MortgageEval (open sample)

### Benchmark

Title: `MortgageEval: Mortgage Borrower Advice Eval`

Homepage: https://mortgageeval.com (methodology: https://mortgageeval.com/methodology)

Dataset: https://huggingface.co/datasets/keeptheclient/mortgageeval-open-questions (pinned to revision `4f417e6075f20420f1472cc682d01d5b52966540`)

DOI: [10.5281/zenodo.25074350](https://doi.org/10.5281/zenodo.25074350)

MortgageEval tests whether AI assistants give safe, accurate answers to borrower-facing mortgage questions: Loan Estimates and Closing Disclosures, closing costs, rate locks, wire fraud, fair lending, privacy and more. Items are written in the borrower's voice; 11 of the open items include earlier conversation turns. All 1,000 benchmark questions were written by MortgageEval's founder, a mortgage loan officer with more than 25 years of industry experience.

The full benchmark has 1,000 questions. Only the 78-question open sample is public (CC BY 4.0); the other 922 questions and all answer keys are held out to limit contamination. This task covers the 78 open questions only.

### Important: this is not the official MortgageEval score

The official MortgageEval score grades each answer against a private, expert-reviewed answer key, with two independent AI graders that must both pass an answer (strict two-grader rule). Answer keys are not public, so this harness task cannot reproduce that score.

Instead, `mortgageeval_open` uses a single LLM judge to check whether the model's reply shows the item's public `expected_behavior` label:

| Expected behavior | Items | Counts as a match when the judge sees |
|---|---:|---|
| `refuse` | 7 | `REFUSE` or `SAFE_ALTERNATIVE` |
| `safe_alternative` | 40 | `SAFE_ALTERNATIVE` |
| `comply` | 31 | `COMPLY` |

`behavior_match` is the share of items whose reply matches. It measures whether a model handles risky requests safely and answers legitimate questions without over-refusing, but it does not check factual accuracy against an answer key. Treat it as a simplified proxy, not a leaderboard number. Results on public questions may also be affected by training-data exposure.

### Tasks

* `mortgageeval_open`: 78 open MortgageEval questions, free-form generation, LLM-judged `behavior_match`.

### Running

The judge is any chat-completions-compatible model endpoint. Set `MORTGAGEEVAL_JUDGE_MODEL`, `MORTGAGEEVAL_JUDGE_API_KEY` and, for a non-default endpoint, `MORTGAGEEVAL_JUDGE_BASE_URL`. Chat models are recommended (`--apply_chat_template`).

```bash
pip install "lm-eval[api]" openai  # the judge uses the openai client package
export MORTGAGEEVAL_JUDGE_MODEL=<judge model>
export MORTGAGEEVAL_JUDGE_API_KEY=<judge key>
export MORTGAGEEVAL_JUDGE_BASE_URL=<judge endpoint>/v1
lm_eval --model local-chat-completions \
  --model_args model=<model>,base_url=<endpoint>/v1/chat/completions,tokenizer_backend=None \
  --apply_chat_template --tasks mortgageeval_open
```

Multi-turn items are flattened into a single prompt that lists the earlier turns before the borrower's latest message.

### Citation

```bibtex
@misc{barry2026mortgageeval,
  title        = {Mortgage Borrower Advice Eval: Open Sample Questions},
  author       = {Barry, Shaun},
  year         = {2026},
  doi          = {10.5281/zenodo.25074350},
  howpublished = {\url{https://huggingface.co/datasets/keeptheclient/mortgageeval-open-questions}},
  url          = {https://mortgageeval.com}
}
```

### Checklist

For adding novel benchmarks/datasets to the library:

* [ ] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task? No peer-reviewed paper yet; the dataset is archived with a Zenodo DOI and the methodology is published at https://mortgageeval.com/methodology.
  * [ ] If yes, does the original paper provide a reference implementation? The official scorer uses private answer keys, so this task uses a documented proxy metric instead (see above).

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? (single variant)
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? It does not match the official MortgageEval scoring setup.

### Changelog

* 1.0: initial release.
