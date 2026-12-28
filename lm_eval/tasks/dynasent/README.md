# DynaSent

### Paper

DynaSent evaluates English sentiment classification with three labels.
Round 1 contains naturally occurring review sentences. Round 2 contains
sentences authored by crowdworkers with feedback from a sentiment model.
[Paper](https://aclanthology.org/2021.acl-long.186/)

### Citation

```bibtex
@inproceedings{potts-etal-2021-dynasent,
  title = {{DynaSent}: A Dynamic Benchmark for Sentiment Analysis},
  author = {Potts, Christopher and Wu, Zhengxuan and Geiger, Atticus and Kiela, Douwe},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  year = {2021},
  pages = {2388--2404},
  doi = {10.18653/v1/2021.acl-long.186}
}
```

### Groups and Tasks

#### Groups

* `dynasent` runs both test sets.

#### Tasks

* `dynasent_r2` is the **Main** task. It evaluates 720 examples
  from the human-and-model-in-the-loop collection round.
* `dynasent_r1` evaluates 3,600 review sentences from the first round.

The tasks use `tasksource/dynasent` at revision
`9d3a175e519f7eb3e4a105317eace574a4fb42a4`. The pinned mirror
provides the sentence and gold label from the DynaSent v1.1 release.
The authors distribute the dataset under CC BY 4.0.
[Pinned data](https://huggingface.co/datasets/tasksource/dynasent/tree/9d3a175e519f7eb3e4a105317eace574a4fb42a4) ·
[Author datasheet](https://github.com/cgpotts/dynasent/blob/707b6208978bfe7ff251a0c3263c9f0552c27b48/dynasent_datasheet.md) ·
[License](https://creativecommons.org/licenses/by/4.0/)

### Metrics

`f1` is macro F1 over the negative, neutral, and positive labels,
matching the averaging used in the paper. `acc` is the fraction of
sentences assigned the correct gold label.

### Implementation notes

The harness scores `negative`, `neutral`, and `positive` as candidate
continuations of a prompt containing the source sentence. Both metrics use
the label with the highest conditional log-likelihood.

### Relation to published setups

The task uses the authors' test sets and macro F1. The paper evaluates
trained sentiment classifiers. These prompts score the sentiment
labels zero-shot.
[Reference implementation](https://github.com/cgpotts/dynasent/tree/707b6208978bfe7ff251a0c3263c9f0552c27b48)

### Source alignment

The two pinned test splits match the v1.1 archive on every sentence and
gold label, in source order. Save the linked archive as `dynasent-v1.1.zip`
to check the examples and the scored requests.
[Author release](https://raw.githubusercontent.com/cgpotts/dynasent/707b6208978bfe7ff251a0c3263c9f0552c27b48/dynasent-v1.1.zip)

```python
import json
from zipfile import ZipFile

from lm_eval.tasks import TaskManager

tasks = TaskManager().load("dynasent")["tasks"]
specs = {"dynasent_r1": ("round01-yelp", 3600), "dynasent_r2": ("round02-dynabench", 720)}
labels = ["negative", "neutral", "positive"]
total = 0
with ZipFile("dynasent-v1.1.zip") as archive:
    for name, (source, expected) in specs.items():
        task = tasks[name]
        blob = archive.read(f"dynasent-v1.1/dynasent-v1.1-{source}-test.jsonl")
        rows = [json.loads(line) for line in blob.splitlines() if line.strip()]
        for raw, doc in zip(rows, task.test_docs(), strict=True):
            assert doc["sentence"] == raw["sentence"]
            assert doc["gold_label"] == raw["gold_label"]
            assert task.doc_to_target(doc) == labels.index(raw["gold_label"])
            assert task.doc_to_choice(doc) == labels
            context = task.fewshot_context(doc=doc, num_fewshot=0)
            assert context == (
                "Classify the sentiment as negative, neutral, or positive.\n"
                f"Sentence: {raw['sentence']}\nSentiment:"
            )
            requests = task.construct_requests(doc, context)
            assert [request.args for request in requests] == [
                (context, " " + label) for label in labels
            ]
        assert len(rows) == expected
        total += len(rows)
print(total)
```

### Baseline results

Both local BF16 runs used the full Round 1 (n = 3,600) and Round 2
(n = 720) test splits with `--seed 1234`. Three choices per sentence
give `mean(1/k) = 0.3333` accuracy under uniform guessing in each round.

| Model | Round 1 `acc` | Round 1 macro F1 | Round 2 `acc` | Round 2 macro F1 |
|---|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | 0.3578 | 0.2401 | 0.3583 | 0.2480 |
| `Qwen/Qwen2.5-0.5B` | 0.5253 | 0.4206 | 0.5000 | 0.4002 |

All predictions were negative or positive. The neutral class had zero
F1 for both checkpoints in both rounds.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks dynasent --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks dynasent --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot sentiment classification for DynaSent v1.1.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source check above covers both test sets from the authors' release.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `dynasent_r2`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
