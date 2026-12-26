# DiscoSense

### Paper

[DiscoSense: Commonsense Reasoning with Discourse Connectives](https://aclanthology.org/2022.emnlp-main.703/)
tests whether a model can choose the most plausible ending given a context
and a discourse connective. The connectives express relations such as cause,
contrast, and exemplification. Each question has one human-verified correct
ending and three distractors.

The dataset is served from [tasksource/discosense](https://huggingface.co/datasets/tasksource/discosense/tree/d61022fd1027544206a18a90d91ff31165094e03)
at revision `d61022fd1027544206a18a90d91ff31165094e03`. The Apache-2.0
Parquet mirror preserves the author's split, fields, choice order, and labels.

### Citation

```bibtex
@inproceedings{bhargava-ng-2022-discosense,
  title = {{DiscoSense}: Commonsense Reasoning with Discourse Connectives},
  author = {Bhargava, Prajjwal and Ng, Vincent},
  booktitle = {Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing},
  year = {2022},
  pages = {10295--10310},
  doi = {10.18653/v1/2022.emnlp-main.703},
  url = {https://aclanthology.org/2022.emnlp-main.703/}
}
```

### Groups and Tasks

#### Tasks

* `discosense` (**Main**): zero-shot `multiple_choice` over the four original
  endings, evaluated on all 3,757 test questions.

### Metrics

* `acc`: fraction of questions for which the highest-loglikelihood ending is
  the gold ending.
* `acc_norm`: accuracy when each ending's loglikelihood is divided by its
  character count. This is the harness's length-normalized diagnostic.

### Implementation notes

The prompt joins `context` and `marker` with one space. The options are
`option_0` through `option_3` in dataset order, and `label` is the zero-based
gold index. This follows the author's [`preprocess_function`](https://github.com/prajjwal1/discosense/blob/main/discosense/perform_inference.py#L53-L73).
The harness scores each ending as a continuation with its standard space
delimiter. The training split supplies examples when few-shot evaluation is
requested explicitly.

### Relation to published setups

The port matches the paper's four-way test-set prediction and accuracy
metric. The paper fine-tunes a multiple-choice classifier on the training
split. This port uses zero-shot conditional loglikelihood from an existing
language model, so its baselines describe a different evaluation setup.

The following check compares the rendered harness task against the author's
raw test JSON. It checks the row ID, prompt, options, and gold label for every
row, then computes the uniform-choice baseline from the actual option counts.

```python
import json
from pathlib import Path
from statistics import mean

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

source = hf_hub_download(
    "prajjwal1/discosense",
    "discosense_test.json",
    repo_type="dataset",
    revision="6d008011ac5b47dcd75029f46901da81382b6d89",
)
raw_rows = json.loads(Path(source).read_text(encoding="utf-8"))
task = TaskManager().load("discosense")["tasks"]["discosense"]
counts = []
for raw, doc in zip(raw_rows, task.test_docs(), strict=True):
    assert doc["idx"] == raw["idx"]
    assert task.doc_to_text(doc) == raw["context"] + " " + raw["marker"]
    choices = task.doc_to_choice(doc)
    assert choices == [raw[f"option_{i}"] for i in range(4)]
    gold = task.doc_to_target(doc)
    assert 0 <= gold < len(choices) and gold == raw["label"]
    assert choices[gold] == raw[f"option_{raw['label']}"]
    counts.append(len(choices))

print(len(counts), mean(1 / k for k in counts))
```

### Baseline results

Both runs use the full test split, `--seed 1234`, and BF16 on an NVIDIA GeForce
RTX 5050 Laptop GPU. All 3,757 test questions have four choices, giving
`mean(1/k) = 0.2500` for uniform guessing.

| Model | n | `acc` | `acc_norm` |
|---|---:|---:|---:|
| `EleutherAI/pythia-160m` | 3,757 | 0.1914 | 0.2404 |
| `Qwen/Qwen2.5-0.5B` | 3,757 | 0.2116 | 0.2821 |

Both models score below chance on `acc`. Character-length normalization raises
both scores. Qwen reaches 0.2821 on `acc_norm` (two-sided exact binomial
`p = 7.26e-6` against uniform guessing), while Pythia reaches 0.2404
(`p = 0.175`). The result depends on how the endings are scored.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks discosense --device cuda:0 --batch_size 32 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks discosense --device cuda:0 --batch_size 16 --seed 1234
```

### Changelog

* **1.0**: initial zero-shot `multiple_choice` task with `acc` and `acc_norm`.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison above matched all 3,757 questions with zero mismatches.

If other tasks on this dataset are already supported (this contribution adds
the first task on this dataset):

* [x] Is the "Main" variant of this task clearly denoted? Yes, `discosense`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
