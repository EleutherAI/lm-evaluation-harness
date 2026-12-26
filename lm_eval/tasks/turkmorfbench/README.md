# TurkMorfBench

## Paper

Title: `TurkMorfBench: A Diagnostic Morphology Benchmark for Turkish Language Models`

Abstract: No paper has been published yet. The benchmark is archived at <https://doi.org/10.5281/zenodo.25641463>.

TurkMorfBench tests word-internal Turkish morphology. Given a stem, the model chooses the correctly inflected or
derived form among distractors that each break a named rule (vowel harmony, consonant alternation, buffer consonants,
suffix order, ...). This task runs the 1,836-item core set: 14 buckets, with both real and nonce stems. Gold forms come
from a rule engine, which was checked against the dictionary of the Turkish Language Association and three Universal
Dependencies treebanks.

Homepage: <https://github.com/ecloudtechnology/turkmorfbench>

Dataset: <https://huggingface.co/datasets/ecloudtech/TurkMorfBench> (CC BY 4.0)

### Citation

```text
@software{turkmorfbench2026,
  title  = {TurkMorfBench: A Diagnostic Morphology Benchmark for Turkish Language Models},
  author = {{eCloud Tech.}},
  year   = {2026},
  doi    = {10.5281/zenodo.25641463},
  url    = {https://github.com/ecloudtechnology/turkmorfbench}
}
```

### Groups, Tags, and Tasks

#### Tasks

* `turkmorfbench`: Multiple-choice selection of the correct Turkish word form, zero-shot.

### Implementation notes

The prompt is `Kelime: {stem}\nÇekimli biçim:`, followed by a space and the candidate. Each candidate's log-likelihood is
divided by its length in **characters**. The built-in `acc_norm` divides by UTF-8 **bytes**, where ç, ğ, ı, ö, ş and ü
count twice, so normalisation would depend on which letters a candidate contains. `utils.py` therefore computes `acc`
itself.

The task was compared with the reference scorer (`turkmorfbench` on PyPI) in float32:

| Model | Reference | This task | Items with a different choice |
|---|---|---|---|
| `Qwen/Qwen3-0.6B` | 61.49% | 61.49% | 0 / 1,836 |
| `JackFram/llama-68m` | 40.31% | 40.31% | 0 / 1,836 |

To repeat the comparison, run
[`esdegerlik.py`](https://github.com/ecloudtechnology/turkmorfbench/blob/main/lm_eval_gorevi/esdegerlik.py) from the
benchmark repository. Items that share a phonological cell are not independent, so the public leaderboard reports
clustered bootstrap intervals; the standard error printed by the harness is computed per item.

### Checklist

For adding novel benchmarks/datasets to the library:

* [ ] Is the task an existing benchmark in the literature?
  * [ ] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

If other tasks on this dataset are already supported:

* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog

* Version 1.0: initial release (data 3.6.0).
