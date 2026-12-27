# CoSQA

### Paper

CoSQA tests whether a Python function answers a natural-language web query.
Each query–function pair has a human-annotated binary label.
[Paper](https://aclanthology.org/2021.acl-long.442/)

### Citation

```bibtex
@inproceedings{huang-etal-2021-cosqa,
  title = {{C}o{SQA}: 20,000+ Web Queries for Code Search and Question Answering},
  author = {Huang, Junjie and Tang, Duyu and Shou, Linjun and Gong, Ming and Xu, Ke and Jiang, Daxin and Zhou, Ming and Duan, Nan},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  year = {2021},
  pages = {5690--5700},
  doi = {10.18653/v1/2021.acl-long.442}
}
```

### Groups and Tasks

#### Tasks

* `cosqa` is the **Main** task. It evaluates binary query–code relevance
  on the 604 labeled development examples.

The task reads `cosqa-dev.json` at revision
`a5772f61e33ef938bcd28df338f2258558d53f22` of `gonglinyuan/CoSQA`.
The mirror's card lists MIT. The authors specify the Computational Use
of Data Agreement for the dataset.
[Pinned mirror](https://huggingface.co/datasets/gonglinyuan/CoSQA/tree/a5772f61e33ef938bcd28df338f2258558d53f22) ·
[Author license statement](https://github.com/Jun-jie-Huang/CoCLR/blob/14ebcacf9e9bc3e7109102632bc63047876f27d2/README.md) ·
[C-UDA](https://spdx.org/licenses/C-UDA-1.0)

### Metrics

* `acc` is the fraction of pairs classified correctly.
* `precision`, `recall`, and `f1` use relevance as the positive label.
* `acc_and_f1` is the arithmetic mean of `acc` and `f1`.

These follow the binary metrics in the authors' evaluator.
[Reference metrics](https://github.com/Jun-jie-Huang/CoCLR/blob/14ebcacf9e9bc3e7109102632bc63047876f27d2/code_qa/utils.py)

### Implementation notes

The prompt contains the query from `doc` and the original code from `code`.
It scores `A` for no and `B` for yes by conditional loglikelihood. The Python
function is presented as text.

### Relation to published setups

The task uses the authors' labeled CoSQA development file and binary
classification metrics. It applies zero-shot letter scoring. The authors
train a code classifier and evaluate it on the separate CodeXGLUE
WebQueryTest, whose public file has no labels.
[Reference experiments](https://github.com/Jun-jie-Huang/CoCLR/blob/14ebcacf9e9bc3e7109102632bc63047876f27d2/README.md) ·
[WebQueryTest](https://github.com/microsoft/CodeXGLUE/tree/main/Text-Code/NL-code-search-WebQuery)

### Source alignment

The Hub development file matches the author's release byte for byte. The
check compares the query, code, labels, and both scoring requests on every
row. Metric outputs were also checked against the reference definitions.
[Author development file](https://github.com/Jun-jie-Huang/CoCLR/blob/14ebcacf9e9bc3e7109102632bc63047876f27d2/data/qa/cosqa-dev.json)

```python
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

task = TaskManager().load("cosqa")["tasks"]["cosqa"]
path = hf_hub_download(
    task.config.dataset_path,
    "cosqa-dev.json",
    repo_type="dataset",
    revision=task.config.dataset_kwargs["revision"],
)
rows = json.loads(Path(path).read_bytes())
for raw, doc in zip(rows, task.validation_docs(), strict=True):
    assert all(doc[key] == raw[key] for key in ("idx", "doc", "code", "label"))
    assert task.doc_to_target(doc) == raw["label"]
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context.startswith(f"Query: {raw['doc']}\n\nPython code:\n{raw['code']}\n\n")
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [(context, " A"), (context, " B")]
print(len(rows))
```

### Baseline results

Both local BF16 runs cover all 604 validation pairs with `--seed 1234`.
Every pair has two choices, giving `mean(1/k) = 0.5000` for uniform guessing.

| Model | `acc` | `precision` | `recall` | `f1` | `acc_and_f1` |
|---|---:|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | 0.4851 | 1.0000 | 0.0064 | 0.0127 | 0.2489 |
| `Qwen/Qwen2.5-0.5B` | 0.4834 | 0.5263 | 0.0319 | 0.0602 | 0.2718 |

Both accuracies are below uniform chance on this split. Pythia's
precision of 1.0000 comes from two positive predictions. Qwen recovered
10 of the 313 relevant pairs.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks cosqa --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks cosqa --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot CoSQA query–code classification.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison above covers every labeled development pair.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `cosqa`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
