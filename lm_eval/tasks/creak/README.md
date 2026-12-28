# CREAK

### Paper

CREAK evaluates whether a model can use entity knowledge and commonsense
reasoning to decide if a claim is true or false.
[Paper](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/5737c6ec2e0716f3d8a7a5c4e0de0d9a-Abstract-round2.html)

### Citation

```bibtex
@inproceedings{onoe2021creak,
  title = {{CREAK}: A Dataset for Commonsense Reasoning over Entity Knowledge},
  author = {Onoe, Yasumasa and Zhang, Michael J.Q. and Choi, Eunsol and Durrett, Greg},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year = {2021}
}
```

### Groups and Tasks

#### Groups

* `creak` runs both public labeled evaluation sets.

#### Tasks

* `creak_dev` is the **Main** task. It evaluates the 1,371 development claims.
* `creak_contrast` evaluates the 500 claims in the authors' contrast set.

The tasks read `dev.json` and `contrast_set.json` from
`amydeng2000/CREAK` at revision `cceb4696560317e920d6512b906263bb425883a1`.
The authors distribute the data under CC BY-SA 4.0. The public test file
withholds labels.
[Pinned data](https://huggingface.co/datasets/amydeng2000/CREAK/tree/cceb4696560317e920d6512b906263bb425883a1) ·
[Datasheet](https://arxiv.org/pdf/2109.01653#page=16) ·
[License](https://creativecommons.org/licenses/by-sa/4.0/)

### Metrics

`acc` is the fraction of claims classified correctly. Both tasks score
claims individually, following the paper's accuracy metric.
The released contrast `pair_id` groups include a singleton and a group
with three claims.

### Implementation notes

The prompt contains the original claim and a true-or-false question.
The harness scores `True` and `False` as continuations. The label in the
source record determines the correct continuation.

### Relation to published setups

The tasks use the authors' development and contrast claims for closed-book
claim verification. The harness scores candidate answers with a zero-shot
language model. The paper evaluates trained classifiers and sequence-to-sequence
models.
[Reference implementation](https://github.com/yasumasaonoe/creak/tree/5e892b28b6dad3e87769cfc01f00a6577ca44068)

### Source alignment

Both pinned files are byte-identical to the author release. Save the
linked files as `dev.json` and `contrast_set.json` to check every claim,
gold label, and likelihood request.
[Dev file](https://raw.githubusercontent.com/yasumasaonoe/creak/5e892b28b6dad3e87769cfc01f00a6577ca44068/data/creak/dev.json) ·
[Contrast file](https://raw.githubusercontent.com/yasumasaonoe/creak/5e892b28b6dad3e87769cfc01f00a6577ca44068/data/creak/contrast_set.json)

```python
import json
from pathlib import Path

from lm_eval.tasks import TaskManager

tasks = TaskManager().load("creak")["tasks"]
files = {"creak_dev": ("dev.json", 1371), "creak_contrast": ("contrast_set.json", 500)}
choices = ["True", "False"]
total = 0
for name, (filename, expected) in files.items():
    task = tasks[name]
    rows = [json.loads(line) for line in Path(filename).read_bytes().splitlines() if line.strip()]
    for raw, doc in zip(rows, task.test_docs(), strict=True):
        fields = ("ex_id", "sentence", "label")
        assert all(doc[key] == raw[key] for key in fields)
        if name == "creak_contrast":
            assert doc["pair_id"] == raw["pair_id"]
        assert task.doc_to_choice(doc) == choices
        assert task.doc_to_target(doc) == choices.index(raw["label"].capitalize())
        context = task.fewshot_context(doc=doc, num_fewshot=0)
        assert context == f"Claim: {raw['sentence']}\nIs this claim true or false?\nAnswer:"
        requests = task.construct_requests(doc, context)
        assert [request.args for request in requests] == [
            (context, " " + choice) for choice in choices
        ]
    assert len(rows) == expected
    total += len(rows)
print(total)
```

### Baseline results

Both local BF16 runs evaluated the full development and contrast sets
with `--seed 1234`. Every claim has two options, giving
`mean(1/k) = 0.5000` for uniform guessing on each split.

| Model | Dev `acc` (n = 1,371) | Contrast `acc` (n = 500) |
|---|---:|---:|
| `EleutherAI/pythia-160m` | 0.5047 | 0.4940 |
| `Qwen/Qwen2.5-0.5B` | 0.4967 | 0.5000 |

Pythia selected `True` for 1,364 of 1,371 development claims and
497 of 500 contrast claims. Qwen selected `False` for 1,368 development
claims and 500 contrast claims.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks creak --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks creak --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds closed-book CREAK dev and contrast evaluation.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison above checks both labeled sets against the authors'
release.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `creak_dev`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
