# E-KAR

### Paper

E-KAR tests analogical reasoning over tuples of words or phrases. Each question
asks which candidate shares the relationship expressed by a query tuple. The
Chinese dataset draws on China's civil service examinations. The English
dataset is translated and revised from the Chinese source.
[Paper](https://aclanthology.org/2022.findings-acl.311/) ·
[Project page](https://ekar-leaderboard.github.io/)

### Citation

```bibtex
@inproceedings{chen-etal-2022-e,
  title = {{E}-{KAR}: A Benchmark for Rationalizing Natural Language Analogical Reasoning},
  author = {Chen, Jiangjie and Xu, Rui and Fu, Ziquan and Shi, Wei and Li, Zhongqiao and Zhang, Xinbo and Sun, Changzhi and Li, Lei and Xiao, Yanghua and Zhou, Hao},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2022},
  year = {2022},
  pages = {3941--3955},
  doi = {10.18653/v1/2022.findings-acl.311}
}
```

### Groups and Tasks

#### Groups

* `ekar` is the **Main** group. It runs both language subsets and reports
  accuracy separately for each language.

#### Tasks

| Task | Language | Test questions |
|---|---|---:|
| `ekar_en` | English | 262 |
| `ekar_zh` | Chinese | 335 |

Both datasets are licensed AFL-3.0. The test splits are pinned to revision
`a4aa3ae597a4308ef79cd34138a2ddeba611ed51` of the `jiangjiechen/ekar_english`
Hub repository and revision `204d96b91f91c546df38a2284d250eb346fe0c77` of
`jiangjiechen/ekar_chinese`.
[English release](https://huggingface.co/datasets/jiangjiechen/ekar_english/tree/a4aa3ae597a4308ef79cd34138a2ddeba611ed51) ·
[Chinese release](https://huggingface.co/datasets/jiangjiechen/ekar_chinese/tree/204d96b91f91c546df38a2284d250eb346fe0c77)

### Metrics

`acc` is the fraction of questions for which the answer label with the highest
conditional loglikelihood matches the source `answerKey`.

### Implementation notes

Each prompt uses a shared English instruction followed by the query and options
in the subset's language. It keeps the source option order and scores the
option letters as continuations after `Answer:`. The adapter finds the gold
index by matching `answerKey` to the ordered labels.

### Relation to published setups

The tasks use the question, options, and accuracy metric from the paper's HARD
Analogical QA setting (§4.4). This port uses a zero-shot letter prompt and
causal language model scoring. The paper evaluates embedding similarity
and trained classifiers (§5.1), and its English results use the v1.0 data.
The English split here uses the revised translations released as v1.1.
[Paper](https://aclanthology.org/2022.findings-acl.311.pdf) ·
[Release notes](https://ekar-leaderboard.github.io/)

### Source alignment

All 597 test questions matched the authors' release. The check compared the
loaded rows and rendered options against the pinned `test.json` files, verified
each gold label and scored continuation, and checked that the evaluator assigns
accuracy 1 to the gold choice and 0 to a distractor. The core check can be
reproduced from the repository root with the harness installed.

```python
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

for task in TaskManager().load("ekar")["tasks"].values():
    path = hf_hub_download(
        task.config.dataset_path,
        "test.json",
        repo_type="dataset",
        revision=task.config.dataset_kwargs["revision"],
    )
    rows = [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]
    for raw, doc in zip(rows, task.test_docs(), strict=True):
        assert raw == doc
        labels, texts = raw["choices"]["label"], raw["choices"]["text"]
        gold = task.doc_to_target(doc)
        assert 0 <= gold < len(labels) and labels[gold] == raw["answerKey"]
        options = "\n".join(f"{label}) {text}" for label, text in zip(labels, texts, strict=True))
        context = task.doc_to_text(doc)
        assert context.endswith(f"\n\nQuery: {raw['question']}\n{options}\nAnswer:")
        requests = task.construct_requests(doc, context)
        assert [request.args for request in requests] == [(context, " " + label) for label in labels]
    print(task.config.task, len(rows))
```

### Baseline results

Both local BF16 runs cover the full pinned test splits with `--seed 1234`.
All 597 questions have four options, giving `mean(1/k) = 0.2500` for uniform
guessing on each subset.

| Model | English `acc` (n = 262) | Chinese `acc` (n = 335) |
|---|---:|---:|
| `EleutherAI/pythia-160m` | 0.2405 | 0.2537 |
| `Qwen/Qwen2.5-0.5B` | 0.2977 | 0.3522 |

Pythia is within one percentage point of uniform chance on both subsets.
Qwen scores above chance by 4.8 points on English and 10.2 points on Chinese.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks ekar --device cuda:0 --batch_size 1 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks ekar --device cuda:0 --batch_size 1 --seed 1234
```

### Changelog

* **1.0** adds HARD Analogical QA for the English and Chinese test splits.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The paper describes the evaluation and gives example prompts. The alignment
check above uses the authors' labeled test release and their answer-key format.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `ekar`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
