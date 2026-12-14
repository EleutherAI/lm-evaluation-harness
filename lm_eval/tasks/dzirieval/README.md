# DziriEval

## Dataset

Title: `DziriEval: Multiple-Choice Evaluation Benchmark for Algerian Darija`

Abstract: A 1,000-question four-option multiple-choice benchmark written natively in Algerian Darja (`arq`), not machine-translated from another language. It covers 20 domains in five macro-categories: popular culture, art and media; physical geography and local identity; history and memory; language mastery and lexicon; and daily life and common sense. The questions carry real Darja phenomena, including Arabizi digits and Darja-French code-switching, so they test the dialect as it is written rather than Modern Standard Arabic.

Homepage: https://huggingface.co/datasets/algerian-nlp/DziriEval

### Citation

```bibtex
@misc{algerian_nlp_dzirieval,
  title  = {DziriEval: Multiple-Choice Evaluation Benchmark for Algerian Darija},
  author = {Touati, Kamel and Algerian NLP Collective},
  year   = {2026},
  url    = {https://huggingface.co/datasets/algerian-nlp/DziriEval}
}
```

### Groups, Tags, and Tasks

#### Groups

* `dzirieval`: the five macro-categories, aggregated with `weight_by_size`, so the group score is the accuracy over all 1,000 questions.

#### Tags

* `dzirieval_tasks`: the five category tasks below.

#### Tasks

* `dzirieval_culture`: popular culture, art and media (150 questions, 3 domains)
* `dzirieval_geography`: physical geography, toponymy and local identity (200 questions, 4 domains)
* `dzirieval_history`: ancient, medieval and revolutionary history (200 questions, 4 domains)
* `dzirieval_language`: Arabizi, slang, code-switching, idioms, proverbs and regional synonyms (300 questions, 6 domains)
* `dzirieval_daily_life`: institutions, bureaucracy, logic and everyday commerce (150 questions, 3 domains)

### Usage

```bash
lm_eval --model hf --model_args pretrained=<model> --tasks dzirieval --batch_size auto
lm_eval --model hf --model_args pretrained=<model> --tasks dzirieval_history
```

### Prompt

Zero-shot only: the dataset has a single `train` split of 1,000 rows, which is the evaluation set, so there is no disjoint split to draw few-shot examples from. The prompt is MMLU-style, with the question, the four lettered options and an Arabic answer marker:

```text
<question in Darja>

A. <option A>
B. <option B>
C. <option C>
D. <option D>
الإجابة:
```

Scoring is loglikelihood over the four option texts (`acc` and `acc_norm`). The letter itself is not scored, because the options are compared by their text; the answer key is mapped to an option index.

### Baselines

* Uniform random choice over four options: `acc` 0.250.
* Majority class: `acc` 0.290 (B and C each hold 290 of 1,000 answers; A 229, D 191).

No model results are claimed here. Any number reported for this task should name the model, the revision and the harness version, because the dataset is small enough that a few points move with the prompt.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task? There is no paper; the dataset card at the homepage above is the reference, and it documents how the questions were written.
  * [ ] If yes, does the original paper provide a reference implementation? No reference implementation is published, so there is nothing to check against. The implementation here is the MMLU-style zero-shot setup described above.
* [x] The dataset is MIT licensed and public on the Hub, with no gating.

If other tasks on this dataset are already supported:

* [x] Not applicable: this is the first task for this dataset. The `dzirieval` group is the "main" variant; the five category tasks are breakdowns of the same questions, not different prompts.

### Changelog

* 2026-12-14: initial version. Zero-shot, `acc` and `acc_norm`, one group plus five category tasks.
