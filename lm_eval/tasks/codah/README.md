# CODAH

### Paper

CODAH tests commonsense reasoning through adversarially authored
sentence completions. Each question presents a short context and four
candidate endings. [Paper](https://aclanthology.org/W19-2008/)

### Citation

```bibtex
@inproceedings{chen-etal-2019-codah,
  title = {{CODAH}: An Adversarially-Authored Question Answering Dataset for Common Sense},
  author = {Chen, Michael and D'Arcy, Mike and Liu, Alisa and Fernandez, Jared and Downey, Doug},
  booktitle = {Proceedings of the 3rd Workshop on Evaluating Vector Space Representations for NLP},
  year = {2019},
  pages = {63--69},
  doi = {10.18653/v1/W19-2008}
}
```

### Groups and Tasks

#### Tasks

* `codah` is the **Main** task. It evaluates all 2,776 questions in the
  authors' final release.

The task uses the `codah` configuration of `jaredfern/codah` at revision
`4b0e0e7f33b3ae8cd8e69bcdfa09af9611d8f3bd`. The Hub names the full release
split `train`. The harness reads it as the evaluation split for this task.
The dataset is available under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
[Pinned data](https://huggingface.co/datasets/jaredfern/codah/tree/4b0e0e7f33b3ae8cd8e69bcdfa09af9611d8f3bd)

### Metrics

`acc` is the fraction of questions for which the highest-scoring ending
matches the gold index.

### Implementation notes

The task uses zero-shot `multiple_choice`. The context comes from the
Hub field `question_propmt`. The harness scores each author-supplied ending
by its summed conditional log-likelihood and keeps the published order.

### Relation to published setups

The five public test folds partition the 2,776-question release. The
harness scores one checkpoint across all of those questions. The paper's
cross-validation experiments train a separate model for each fold.
[Reference implementation](https://github.com/Websail-NU/CODAH/tree/acf7ffa4041ade86c6f7dd2f92fb08c957350280)

### Source alignment

All 2,776 prompts, ordered endings, gold indices, and scored requests matched
the authors' full TSV. Save the linked file as `full_data.tsv` to repeat
the check. [Author TSV](https://raw.githubusercontent.com/Websail-NU/CODAH/acf7ffa4041ade86c6f7dd2f92fb08c957350280/data/full_data.tsv)

```python
from pathlib import Path

from lm_eval.tasks import TaskManager

task = TaskManager().load("codah")["tasks"]["codah"]
lines = Path("full_data.tsv").read_text(encoding="utf-8-sig").split("\n")
rows = [line.split("\t") for line in lines if line.strip()]
for row, doc in zip(rows, task.test_docs(), strict=True):
    _, prompt, *endings, gold = row
    assert task.doc_to_text(doc) == prompt
    assert task.doc_to_choice(doc) == endings
    assert task.doc_to_target(doc) == int(gold)
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context == prompt
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (prompt, " " + ending) for ending in endings
    ]
assert len(rows) == 2776
print(len(rows))
```

### Baseline results

Both local BF16 runs used the full 2,776-question release and `--seed 1234`.
Across the evaluated data, every question has four endings, giving
`mean(1/k) = 0.2500` for uniform guessing.

| Model | `acc` (n = 2,776) |
|---|---:|
| `EleutherAI/pythia-160m` | 0.3437 |
| `Qwen/Qwen2.5-0.5B` | 0.4607 |

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks codah --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks codah --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot CODAH sentence completion.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source check above verifies every example against the authors' release.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `codah`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
