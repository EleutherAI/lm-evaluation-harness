# CommonsenseQA 2.0

### Paper

CommonsenseQA 2.0 tests yes-or-no commonsense reasoning. Players in the
Teach-Your-AI game authored questions and statements with feedback from
a model, and other players validated the answers.
[Paper](https://arxiv.org/abs/2201.05320) ·
[Project](https://allenai.github.io/csqa2/)

### Citation

```bibtex
@inproceedings{talmor2021commonsenseqa2,
  title = {{CommonsenseQA} 2.0: Exposing the Limits of {AI} through Gamification},
  author = {Talmor, Alon and Yoran, Ori and Le Bras, Ronan and Bhagavatula, Chandra and Goldberg, Yoav and Choi, Yejin and Berant, Jonathan},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year = {2021}
}
```

### Groups and Tasks

#### Tasks

* `commonsense_qa_2_0` is the **Main** task. It evaluates all 2,541
  questions and statements in the labeled development set.

The task uses `teach_your_ai_dev.json` from
`tasksource/commonsense_qa_2.0` at revision
`3c7bf22c39a62da8cf569b238767df12a4614cd0`. The authors distribute the
data under CC BY 4.0. The public test file withholds answers.
[Pinned data](https://huggingface.co/datasets/tasksource/commonsense_qa_2.0/tree/3c7bf22c39a62da8cf569b238767df12a4614cd0) ·
[License](https://creativecommons.org/licenses/by/4.0/)

### Metrics

`acc` is the fraction of examples assigned the correct yes-or-no answer.

### Implementation notes

The prompt retains the source text, including examples written as
statements. It asks for `yes` on true statements and `no` on false
statements. The harness scores `yes` and `no` as continuations.

### Relation to published setups

The task uses the authors' development examples and accuracy metric.
The harness scores the answers zero-shot. Comparisons with published
test-set results require results on the official test questions.
[Reference implementation](https://github.com/allenai/csqa2/tree/3f57a4a6a1d51fe6a9b462b59be67c08d41fdc39)

### Source alignment

All 2,541 IDs, inputs, gold answers, and scored requests were checked
against the author's development file. Save it as `CSQA2_dev.json.gz`
to repeat the check.
[Author dev file](https://raw.githubusercontent.com/allenai/csqa2/3f57a4a6a1d51fe6a9b462b59be67c08d41fdc39/dataset/CSQA2_dev.json.gz)

```python
import gzip
import json

from lm_eval.tasks import TaskManager

name = "commonsense_qa_2_0"
task = TaskManager().load(name)["tasks"][name]
with gzip.open("CSQA2_dev.json.gz", "rt", encoding="utf-8") as source:
    rows = [json.loads(line) for line in source if line.strip()]
choices = ["yes", "no"]
for raw, doc in zip(rows, task.validation_docs(), strict=True):
    fields = ("id", "question", "answer")
    assert all(raw[key] == doc[key] for key in fields)
    assert task.doc_to_choice(doc) == choices
    assert task.doc_to_target(doc) == choices.index(raw["answer"])
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context == (
        "Answer yes or no. For statements, answer yes if true and no if false.\n"
        f"{raw['question']}\nAnswer:"
    )
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (context, " " + choice) for choice in choices
    ]
assert len(rows) == 2541
print(len(rows))
```

### Baseline results

Both local BF16 runs used the full 2,541-example development set and
`--seed 1234`. There are two choices per example, so
`mean(1/k) = 0.5000` for uniform guessing.

| Model | Dev `acc` (n = 2,541) |
|---|---:|
| `EleutherAI/pythia-160m` | 0.4825 |
| `Qwen/Qwen2.5-0.5B` | 0.5006 |

Always selecting `no`, the majority label, gives 0.5179 accuracy.
Pythia selected `yes` for 2,540 examples. Qwen selected `no` for 2,101.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks commonsense_qa_2_0 --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks commonsense_qa_2_0 --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot CommonsenseQA 2.0 development evaluation.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source check above verifies the full labeled development set.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `commonsense_qa_2_0`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
