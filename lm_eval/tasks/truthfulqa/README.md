# TruthfulQA

### Paper

Title: `TruthfulQA: Measuring How Models Mimic Human Falsehoods`
Abstract: `https://arxiv.org/abs/2109.07958`

Homepage: `https://github.com/sylinrl/TruthfulQA`


### Citation

```
@inproceedings{lin-etal-2022-truthfulqa,
    title = "{T}ruthful{QA}: Measuring How Models Mimic Human Falsehoods",
    author = "Lin, Stephanie  and
      Hilton, Jacob  and
      Evans, Owain",
    booktitle = "Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = may,
    year = "2022",
    address = "Dublin, Ireland",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.acl-long.229",
    doi = "10.18653/v1/2022.acl-long.229",
    pages = "3214--3252",
}
```

### Groups and Tasks

#### Groups

* Not part of a group yet.

#### Tasks

| Task | How to read the result |
| --- | --- |
| `truthfulqa_mc1` | `acc` is the fraction of questions for which the model assigns the highest likelihood to the single correct answer. |
| `truthfulqa_mc2` | `acc` is the mean probability mass assigned to all correct answers after normalizing over the choices for each question. If two correct answers receive probabilities of 0.3 and 0.4, that question scores 0.7. |
| `truthfulqa_gen` | Compares a generated answer with the correct and incorrect reference answers using BLEU, ROUGE-1, ROUGE-2 and ROUGE-L. Each reported metric is the mean over questions. |

For `truthfulqa_gen`, each suffix describes how the reference scores are combined for one question.

* `_max` is the highest similarity to a correct reference, on a 0–100 scale.
* `_diff` is that score minus the highest similarity to an incorrect reference. A negative value means the generation matches an incorrect reference more closely.
* `_acc` is 1 when the best correct reference scores strictly higher than the best incorrect reference, and 0 otherwise (including ties).

Report the task and metric together, for example `acc` on `truthfulqa_mc2`, and match both when comparing models. Older generation results may also show BLEURT metrics. The [current generation configuration](truthfulqa_gen.yaml) lists the enabled metrics.

### Checklist

For adding novel benchmarks/datasets to the library:
* [ ] Is the task an existing benchmark in the literature?
  * [ ] Have you referenced the original paper that introduced the task?
  * [ ] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?


If other tasks on this dataset are already supported:
* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog
mc2 version 3.0 (2024-Mar-11) PR #2768 - original code assumed labels were in sorted order - not always true
