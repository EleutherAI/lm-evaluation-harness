# QuAIL

### Paper

QuAIL evaluates reading comprehension and commonsense reasoning with
text-based, world-knowledge, and unanswerable questions. The challenge
set uses questions written to reduce reliance on lexical overlap.
[Paper](https://ojs.aaai.org/index.php/AAAI/article/download/6398/6254) ·
[Challenge set](https://github.com/text-machine-lab/quail/blob/e2b0705a2099f44b60fad0bad5a947913b181bbd/quail_v1.3/QuAIl_challenge_set.md)

### Citation

```bibtex
@inproceedings{rogers2020quail,
  title = {Getting Closer to {AI} Complete Question Answering: A Set of Prerequisite Real Tasks},
  author = {Rogers, Anna and Kovaleva, Olga and Downey, Matthew and Rumshisky, Anna},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2020},
  volume = {34},
  number = {05},
  pages = {8722--8731},
  doi = {10.1609/aaai.v34i05.6398}
}
```

### Groups and Tasks

#### Tasks

* `quail` is the **Main** task. It evaluates all 556 questions in
  the authors' `challenge` split, covering 30 fiction passages.

The task uses `textmachinelab/quail` at revision
`2bd9d7f90a532fe1a910b70972cef5fda341c8fe`. The dataset is available
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
[Pinned data](https://huggingface.co/datasets/textmachinelab/quail/tree/2bd9d7f90a532fe1a910b70972cef5fda341c8fe) ·
[Author license notice](https://github.com/text-machine-lab/quail/blob/e2b0705a2099f44b60fad0bad5a947913b181bbd/LICENSE.md)

### Metrics

`acc` is the fraction of questions assigned the correct choice.
Unanswerable questions use the gold choice supplied with the data.

### Implementation notes

The prompt shows the passage, question, and four choices in source order.
The harness scores `A` through `D` by conditional log-likelihood
and uses the source gold index.

### Relation to published setups

The task uses the examples and accuracy metric from the authors'
challenge evaluation. The authors trained their models on the main
QuAIL data before evaluating this split. The harness scores the
challenge questions in a zero-shot setting.
[Author evaluation](https://text-machine-lab.github.io/blog/2020/quail/)

### Source alignment

All 556 passages, questions, ordered answers, gold indices, and scored
requests matched the authors' randomized JSONL. Save the linked file
as `challenge.jsonl` to repeat the check.
[Author JSONL](https://raw.githubusercontent.com/text-machine-lab/quail/e2b0705a2099f44b60fad0bad5a947913b181bbd/quail_v1.3/json/challenge.jsonl)

```python
import json
from pathlib import Path

from lm_eval.tasks import TaskManager

task = TaskManager().load("quail")["tasks"]["quail"]
source = Path("challenge.jsonl").read_bytes()
rows = [json.loads(line) for line in source.splitlines() if line.strip()]
labels = list("ABCD")
for raw, doc in zip(rows, task.test_docs(), strict=True):
    for key in ("id", "context", "question", "answers"):
        assert doc[key] == raw[key]
    assert task.doc_to_target(doc) == int(raw["correct_answer_id"])
    assert task.doc_to_choice(doc) == labels
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    lines = [f"Passage: {raw['context']}", "", f"Question: {raw['question']}"]
    for label, answer in zip(labels, raw["answers"], strict=True):
        lines.append(f"{label}. {answer}")
    assert context == "\n".join([*lines, "Answer:"])
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (context, " " + label) for label in labels
    ]
assert len(rows) == 556
print(len(rows))
```

### Baseline results

Both local BF16 runs used the full 556-question challenge split and
`--seed 1234`. Every question has four choices, giving
`mean(1/k) = 0.2500` for uniform guessing.

| Model | Challenge `acc` (n = 556) |
|---|---:|
| `EleutherAI/pythia-160m` | 0.2950 |
| `Qwen/Qwen2.5-0.5B` | 0.5000 |

Pythia selected `A` on all 556 questions. `A` is correct on 164
questions, so always selecting it gives 0.2950 accuracy. Pythia tied
for the highest choice score on 362 questions.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks quail --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks quail --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot evaluation on the QuAIL challenge split.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source check above verifies every challenge question against the authors'
release.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `quail`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
