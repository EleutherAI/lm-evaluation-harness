# LAB-Bench

### Paper

Title: `LAB-Bench: Measuring Capabilities of Language Models for Biology Research`

Abstract: https://arxiv.org/abs/2407.10362

LAB-Bench (Language Agent Biology Benchmark) is a dataset of biology research
questions from FutureHouse, covering literature search, figure and table
reasoning, database retrieval, protocol troubleshooting, DNA/protein sequence
manipulation and molecular cloning. Every question is multiple choice and
carries an extra "Insufficient information to answer the question" option, so a
model can abstain instead of guessing, and the benchmark scores abstention
explicitly.

Homepage: https://github.com/Future-House/LAB-Bench

Dataset: https://huggingface.co/datasets/futurehouse/lab-bench (public release,
about 80% of the full dataset; the remaining 20% is held out to monitor
training contamination). Pinned here at revision
`5c77cec648430f30611808808861eb86f81d5eaa`.

### Citation

```bibtex
@article{laurent2024labbench,
  title={LAB-Bench: Measuring Capabilities of Language Models for Biology Research},
  author={Laurent, Jon M. and Janizek, Joseph D. and Ruzo, Michael and Hinks, Michaela M. and Hammerling, Michael J. and Narayanan, Siddharth and Ponnapati, Manvitha and White, Andrew D. and Rodriques, Samuel G.},
  journal={arXiv preprint arXiv:2407.10362},
  year={2024}
}
```

### Groups and Tasks

#### Groups

* `lab_bench`: **main variant.** The four text-only subsets, run the way the
  paper runs them: zero-shot chain-of-thought generation, answer parsed out of
  `[ANSWER]` tags.
* `lab_bench_mc`: the same four subsets as loglikelihood multiple choice. Does
  not match any published setup; see "Choosing a variant".

#### Tasks

| task | subset | questions |
|---|---|---|
| `lab_bench_cloning_scenarios` / `..._mc` | multi-step molecular cloning scenarios | 33 |
| `lab_bench_dbqa` / `..._mc` | questions answerable from biological databases | 520 |
| `lab_bench_protocolqa` / `..._mc` | troubleshooting a protocol given its full text | 108 |
| `lab_bench_seqqa` / `..._mc` | DNA/protein sequence manipulation | 600 |

The other four LAB-Bench subsets are **not** implemented here. `FigQA` and
`TableQA` require images, and `LitQA2` and `SuppQA` require retrieving the
source paper or its supplementary material, which is outside what this harness
evaluates.

### Metrics

Following the upstream evaluator
([`labbench/evaluator.py`](https://github.com/Future-House/LAB-Bench/blob/main/labbench/evaluator.py)),
both variants report three metrics. A question is *sure* when the model did
not pick the refusal option.

* `acc`: correct answers / all questions.
* `precision`: correct answers / sure answers.
* `coverage`: sure answers / all questions.

They satisfy `acc = precision * coverage` exactly, so only two are
independent.

`precision` is a ratio of two sums rather than a mean over questions. Group
aggregation can only weight by subset size, which would be the wrong weighting
for it, so `precision` is reported per subset and not aggregated; `acc` and
`coverage` are means and are aggregated, weighted by subset size.

The main variant reports one extra metric that is **not** from upstream:

* `parse_failure`: the fraction of answers that could not be parsed. Such
  answers are already scored as incorrect, so a high value means the score is
  measuring instruction following rather than biology. Read it before reading
  anything else.

`acc_norm` is not reported by `lab_bench_mc`: the scored continuations are
single answer letters, so length normalisation carries no information.

### Choosing a variant

`lab_bench` is the main variant because it is the benchmark as published:
zero-shot chain-of-thought, answer parsed from the generated text. That setup
is load-bearing, not incidental. The chain-of-thought requirement is what
exposes the model's reasoning on questions that take several steps — a cloning
scenario or a sequence manipulation is not a recall lookup — and, more
importantly, it is what makes abstention a genuine act: the model has to decide
for itself that a question cannot be answered and write that out. `precision`
and `coverage` carry their intended meaning only under those conditions.
Anything measuring reasoning or calibrated abstention on LAB-Bench should use
this variant.

`lab_bench_mc` is a concession to a practical limit. A model whose instruction
following is too weak to emit `[ANSWER]X[/ANSWER]` scores near zero on the main
variant whatever it knows about biology, so for such models the main variant
measures format compliance rather than biology (the baselines below show this
happening). Scoring the loglikelihood of each answer letter and taking the
argmax sidesteps the format entirely, which also makes the variant cheap, fully
deterministic, and runnable on backends that only expose loglikelihoods.

The cost is exactly the property above: under argmax the model never *decides*
to abstain — the refusal option is just one more letter being scored — so
`precision` and `coverage` measure something weaker in `_mc` than in the main
variant, and `_mc` scores match no published setup.

### Implementation notes

* **Prompt.** The main variant reproduces upstream's `MCQ_INSTRUCT_TEMPLATE`
  from
  [`labbench/zero_shot.py`](https://github.com/Future-House/LAB-Bench/blob/main/labbench/zero_shot.py)
  verbatim, including the chain-of-thought line (upstream fills its `{cot}`
  slot from `chembench.constant.COT_PROMPT`, which is `Think step by step.`,
  and `BaseZeroShotAgent` has `use_cot=True` by default) and the `[ANSWER]`
  formatting instructions. Upstream then passes the prompt through
  `chembench.utils.post_process_prompts`, which strips `\ce{}`, `$…$`,
  `\pu{}`, `[START_SMILES]` and `[START_RXNSMILES]` markup; none of those
  patterns occurs in any of the 1261 questions of these four subsets, so that
  step is a no-op here and `chembench` is not a dependency.
  The `_mc` variant keeps the first two lines of the same template and drops
  the chain-of-thought line and the `[ANSWER]` instructions, which only apply
  to free-form generation.
* **Answer parsing (main variant).** `chembench`'s `MCQ_REGEX_TEMPLATE_1` is
  reproduced to find the tagged answer, and the first tagged letter that is a
  valid option is taken. `chembench` has further untagged fallbacks; of those,
  only "the whole completion is a single letter" is reproduced. An answer that
  cannot be parsed is scored as incorrect but *sure*, which is upstream's
  behaviour.
* **Refusal option.** `Insufficient information to answer the question`, copied
  verbatim from
  [`labbench/utils.py`](https://github.com/Future-House/LAB-Bench/blob/main/labbench/utils.py)
  (no trailing period). It is added to each question's options, as upstream
  does, and is never the gold answer.
* **Option order.** Upstream builds the option list as
  `[ideal, refusal, *distractors]` and shuffles it with an unseeded
  `random.shuffle`, so its option order changes from run to run. Both variants
  here build the same list and shuffle it with a seed derived from the question
  id, so the rendered prompt for a given question is stable across runs and
  does not depend on `--limit` or on dataset row order. This matters in
  practice: small models have a strong bias towards the first option.
* **Generation length.** Upstream sets no token budget; the main variant uses
  `max_gen_toks: 512` with no stop sequences, as `medqa_4options_cot` does. A
  base model that never emits an end-of-text token will generate the full
  budget on every question, which is slow. (Note: some models, e.g. the Qwen2.5
  family, ship a `generation_config.json` whose `max_new_tokens` overrides the
  harness-supplied length, so the effective budget for those models is the
  model's own default rather than 512; this does not change scores, since the
  instruct models stop at EOS and base-model output is unparseable either way.)
* **ProtocolQA** prepends `Protocol: <protocol>\n\n` to the question, matching
  both upstream's data layout and the `inspect_evals` port.
* **Canary string.** Each record carries the LAB-Bench canary GUID. It is kept
  out of the prompt; it exists to let model builders filter the dataset out of
  training corpora, not to be shown to the model.
* **Subtasks.** Each record also carries a finer `subtask` label (15 kinds in
  SeqQA, 10 in DbQA). It is not used: upstream reports at subset granularity.

### Relation to published setups

The paper states that it used zero-shot chain-of-thought prompting for all
models, parsed answers from the text completions, and gave no model any tools
including internet access. `lab_bench` follows that setup: the prompt is
upstream's verbatim, the parse follows upstream's, and the three metrics are
upstream's definitions. Scores from it are still not guaranteed to match
published numbers, because the public release is about 80% of the data the
paper evaluates and because upstream reshuffles options unseeded on every run.

`lab_bench_mc` matches no published setup and its scores should not be
compared with the paper's.

The `inspect_evals` port
([`src/inspect_evals/lab_bench`](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/lab_bench))
also generates and parses, with its own template and `ANSWER: $LETTER` format.
Two deliberate differences from it:

1. `inspect_evals` writes the refusal option as `Insufficient information to
   answer the question.` with a trailing period; the upstream repository has no
   period. This implementation follows upstream.
2. `inspect_evals` appends the refusal option last and then shuffles; upstream
   inserts it in second position and then shuffles. Both end up shuffled, but
   this implementation keeps upstream's construction order.

### Baseline results

All runs use greedy decoding and `--seed 1234`. The multiple-choice variant is
deterministic (it scores fixed continuations), so its numbers reproduce
exactly. Chance accuracy for this dataset is **~0.193**, not 0.25: each
question has 5–9 options (ideal + refusal + 3–6 distractors, mean ≈ 5.25), so
uniform guessing scores `mean(1/k) ≈ 0.193` at the group level.

**Multiple-choice variant (`lab_bench_mc`), full dataset (1261 questions):**

| model | acc | coverage | vs chance (0.193) |
|---|---|---|---|
| Qwen2.5-0.5B (base) | 0.2355 | 0.868 | z ≈ +3.8, p ≈ 1e-4 |
| Qwen2.5-0.5B-Instruct | 0.2260 | 0.761 | z ≈ +3.0, p ≈ 0.003 |
| EleutherAI/pythia-160m | 0.2046 | 0.807 | z ≈ +1.1, p ≈ 0.28 |

**Main variant (`lab_bench`), 183-question pilot (`--limit 50` per subset):**

| model | acc | coverage | parse_failure |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.109 | 0.924 | 0.503 |
| Qwen2.5-0.5B (base) | 0.011 | 0.978 | 0.924 |
| EleutherAI/pythia-160m | 0.000 | 1.000 | 1.000 |

These baselines are read along two axes.

**0.5B base vs pythia-160m — a knowledge gap the two variants treat differently.**

* Under the main variant the two cannot be told apart: both sit at the floor
  (accuracy 0.011 and 0.000), because neither reliably emits
  `[ANSWER]X[/ANSWER]` — `parse_failure` is 0.92 and 1.00 (the one gap, base's
  14 SeqQA questions that do parse, is why it is 0.92 and not 1.00). At this
  scale the main variant cannot exercise a knowledge difference at all.
* Under `_mc` a knowledge signal appears: on the full dataset 0.5B-base is
  significantly above chance (0.2355, z ≈ +3.9, p ≈ 1e-4) while pythia-160m is
  not (0.2046, z ≈ +1.1, p ≈ 0.28). Report this against the chance baseline, not
  head-to-head — the base-vs-pythia difference directly is only ~1.9σ
  (p ≈ 0.06) and is not a significant separation. This contrast, recovered under
  `_mc` and invisible under the main variant, is the reason the `_mc` variant
  exists. The signal is concentrated in SeqQA; on CloningScenarios both score
  below chance.

**0.5B-Instruct vs 0.5B base — same backbone, instruction tuning added.**

* Under the main variant instruction tuning is what moves the needle:
  `parse_failure` drops from 0.92 (base) to 0.50 (instruct), z ≈ −8.9. Same
  pretraining, so the constraint the main variant is hitting is
  instruction-following, not knowledge. And even the instruct model is only
  half-parseable at 0.5B (main-variant accuracy 0.109, below its own `_mc`
  0.226), so the main variant needs a larger, more instruction-following model
  to be useful.
* Under `_mc` their accuracy is statistically tied (0.226 vs 0.235, p ≈ 0.57),
  but the instruct model's coverage is much lower (0.761 vs 0.868, z ≈ −6.9): it
  picks the refusal option more often without being any more correct. Alignment
  made it abstain more, not know more — which is exactly what `acc` alone cannot
  see and why the port carries `precision` and `coverage`.

Caveat on the pilot: `--limit N` takes the **first** N questions of each subset,
not a random sample, so the 183-question main-variant numbers are a fixed,
reproducible slice rather than an estimate of the full-set mean. The base and
pythia main-variant scores are saturated at the floor (≈0), so a full run would
not move them; only 0.5B-Instruct's 0.109 would tighten.

### Changelog

* **1.0**: initial contribution. Both variants added for the four text-only
  subsets — `lab_bench` (main, generative chain-of-thought) and `lab_bench_mc`
  (loglikelihood multiple choice) — with `accuracy` / `precision` / `coverage`
  from the upstream evaluator and a `parse_failure` diagnostic on the main
  variant.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The reference implementation is
[`Future-House/LAB-Bench`](https://github.com/Future-House/LAB-Bench). Its
prompt template, refusal option, option construction, answer-parsing regex and
`accuracy` / `precision` / `coverage` definitions were read off that code and
its `chembench` dependency, and are cited file by file above. It cannot be run
head-to-head against this task: it calls hosted APIs, and it reshuffles the
options unseeded on every run, so even the same model on the same question
sees a different prompt. What was checked instead, per question over all 1261
questions, is that the rendered option list is exactly
`[ideal, refusal, *distractors]` permuted, that `options[gold] == ideal` and
that `options[refusal_index]` is the refusal string.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant?
