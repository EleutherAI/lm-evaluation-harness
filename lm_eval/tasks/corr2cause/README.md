# Corr2Cause

### Paper

Corr2Cause tests whether a causal hypothesis follows from a set of
observational statistical relationships between variables.
[Paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/7b75a7339dfb256ee4b4bec028a6890b-Paper-Conference.pdf)

### Citation

```bibtex
@inproceedings{jin2024corr2cause,
  title = {Can Large Language Models Infer Causation from Correlation?},
  author = {Jin, Zhijing and Liu, Jiarui and Lyu, Zhiheng and Poff, Spencer and Sachan, Mrinmaya and Mihalcea, Rada and Diab, Mona and Schölkopf, Bernhard},
  booktitle = {International Conference on Learning Representations},
  year = {2024}
}
```

### Groups and Tasks

#### Tasks

* `corr2cause` is the **Main** task. It evaluates all 1,162 examples
  in the authors' original binary test split.

The task reads `test.csv` from `causal-nlp/corr2cause` at revision
`42ba12c769e11ff6427c9f52d7db58e3f9bf3e53`. The authors' supplementary
data archive is distributed under CC0 1.0. The reference repository
uses the MIT license.
[Pinned data](https://huggingface.co/datasets/causal-nlp/corr2cause/tree/42ba12c769e11ff6427c9f52d7db58e3f9bf3e53) ·
[Archive rights](https://api.datacite.org/dois/10.17617/3.VYGWHY) ·
[Reference license](https://github.com/causalNLP/corr2cause/blob/21d80350e27a6206f536cf90a09e95d9e856c761/LICENSE)

### Metrics

`f1` is F1 for the valid class, label `1`, as in the paper.
`precision` and `recall` also use the valid class. `acc` is the
fraction of examples classified correctly.

### Implementation notes

The prompt retains the published premise and hypothesis. The harness
scores `No` and `Yes` as candidate continuations. A `Yes` answer means
the hypothesis necessarily follows from the premise.

### Relation to published setups

The task uses the original binary test split and the paper's four
metrics. It scores two fixed responses by log-likelihood. The reference
experiments include open-ended generation with answer normalization
and trained classifiers.
[Reference implementation](https://github.com/causalNLP/corr2cause/blob/21d80350e27a6206f536cf90a09e95d9e856c761/code/run_model.py)

### Source alignment

All 1,162 inputs and gold labels were compared with the authors' CSV.
The check also verifies the two likelihood requests for every example.
Save the linked file as `test.csv` to repeat it.
[Author test file](https://huggingface.co/datasets/causal-nlp/corr2cause/resolve/42ba12c769e11ff6427c9f52d7db58e3f9bf3e53/test.csv)

```python
import csv

from lm_eval.tasks import TaskManager

task = TaskManager().load("corr2cause")["tasks"]["corr2cause"]
with open("test.csv", encoding="utf-8", newline="") as source:
    rows = list(csv.DictReader(source))
choices = ["No", "Yes"]
for raw, doc in zip(rows, task.test_docs(), strict=True):
    assert doc["input"] == raw["input"]
    assert task.doc_to_target(doc) == int(raw["label"])
    assert task.doc_to_choice(doc) == choices
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context == (
        f"{raw['input']}\n\n"
        "Does the hypothesis necessarily follow from the premise? Answer Yes or No.\nAnswer:"
    )
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (context, " " + choice) for choice in choices
    ]
assert len(rows) == 1162
print(len(rows))
```

### Baseline results

Both local BF16 runs used the full 1,162-example test split and
`--seed 1234`. Two choices per example give
`mean(1/k) = 0.5000` accuracy under uniform guessing.

| Model | Valid-class F1 | Precision | Recall | `acc` |
|---|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | 0.1017 | 0.1304 | 0.0833 | 0.7719 |
| `Qwen/Qwen2.5-0.5B` | 0.0000 | 0.0000 | 0.0000 | 0.8451 |

Always choosing the majority label, invalid, gives 0.8451 accuracy and 0.0000 valid-class F1.
Qwen classified every example as invalid.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks corr2cause --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks corr2cause --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot Corr2Cause evaluation on the original binary test set.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source check above covers every example in the original binary test set.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `corr2cause`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
