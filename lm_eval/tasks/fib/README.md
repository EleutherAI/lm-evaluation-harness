# Factual Inconsistency Benchmark (FIB)

### Paper

FIB tests whether a language model prefers a factually consistent summary of
a news article. Each example pairs a verified gold summary with a factually
inconsistent summary of the same article. [Paper](https://aclanthology.org/2023.findings-acl.322/)

The `r-three/fib` Hub repository is pinned at revision
`e8aa28670485bbe09d7cc3ce8a47ea4186f01429`. The dataset is licensed under
CC BY 4.0. [Pinned dataset](https://huggingface.co/datasets/r-three/fib/tree/e8aa28670485bbe09d7cc3ce8a47ea4186f01429) · [Dataset license](https://github.com/r-three/fib/blob/master/dataset_LICENSE)

### Citation

```bibtex
@inproceedings{tam-etal-2023-evaluating,
  title = {Evaluating the Factual Consistency of Large Language Models Through News Summarization},
  author = {Tam, Derek and Mascarenhas, Anisha and Zhang, Shiyue and Kwan, Sarah and Bansal, Mohit and Raffel, Colin},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2023},
  year = {2023},
  pages = {5220--5255},
  doi = {10.18653/v1/2023.findings-acl.322},
  url = {https://aclanthology.org/2023.findings-acl.322/}
}
```

### Groups and Tasks

#### Groups

* `fib` is the **Main** group. It runs zero-shot `multiple_choice` over both
  subsets and reports their accuracies separately, following the dataset card.

#### Tasks

| Task | Source | Summary pairs | Articles |
|---|---|---:|---:|
| `fib_xsum` | XSum | 3,122 | 500 |
| `fib_cnn_dm` | CNN/DailyMail | 457 | 96 |

The table counts pairs and distinct article IDs in the pinned public release.

### Metrics

`acc` is the fraction of pairs where the highest conditional loglikelihood
is assigned to the gold summary.

### Implementation notes

The prompt is the `input` field, corresponding to the `[input]` template in
the reference implementation. The summaries keep their `list_choices` order,
and `lbl` selects the gold summary. Each continuation keeps its published
leading whitespace. A continuation that starts with a non-whitespace
character receives a single space to separate it from the article. [Reference templates](https://github.com/r-three/fib/blob/master/src/data/templates.py)

The public release stores both subsets in one test split. The subtasks
filter on `dataset` and preserve the order within each subset.

### Relation to published setups

The paper's scoring ablation reports raw conditional loglikelihood as one
scoring rule. This port uses that rule with the single `[input]` prompt. The
paper's main results use token-length-normalized pointwise mutual information
and aggregate scores across prompts. The scores below describe the
single-prompt conditional loglikelihood setup. [Scoring ablation](https://aclanthology.org/2023.findings-acl.322.pdf#page=7)

Run the following from the harness checkout to check the two tasks against
the author's pinned test JSONL. The check verifies the article, ordered
scoring requests, and gold label for every pair, including the independent
`correct_choice` field.

```python
import json
from pathlib import Path
from statistics import mean

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

source = hf_hub_download(
    "r-three/fib",
    "test.jsonl",
    repo_type="dataset",
    revision="e8aa28670485bbe09d7cc3ce8a47ea4186f01429",
)
raw = [json.loads(line) for line in Path(source).read_bytes().splitlines() if line.strip()]
tasks = TaskManager().load("fib")["tasks"]
for subset, name in (("xsum", "fib_xsum"), ("cnn_dm", "fib_cnn_dm")):
    task = tasks[name]
    counts = []
    for row, doc in zip(
        (row for row in raw if row["dataset"] == subset),
        task.test_docs(),
        strict=True,
    ):
        assert doc == row
        context = task.doc_to_text(doc)
        assert context == row["input"]
        gold = task.doc_to_target(doc)
        assert gold == row["lbl"]
        assert 0 <= gold < len(row["list_choices"])
        assert row["list_choices"][gold] == row["correct_choice"]
        expected = [
            (row["input"], choice if choice[:1].isspace() else " " + choice)
            for choice in row["list_choices"]
        ]
        requests = task.construct_requests(doc, context)
        assert all(request.request_type == "loglikelihood" for request in requests)
        assert [request.args for request in requests] == expected
        counts.append(len(requests))

    print(name, len(counts), mean(1 / k for k in counts))
```

### Baseline results

Both models were run in BF16 on an NVIDIA GeForce RTX 5050 Laptop GPU with
`--seed 1234`. The runs cover all 3,579 summary pairs. Every pair has two
choices, so uniform guessing gives `mean(1/k) = 0.5000` on both subsets.

| Model | XSum `acc` (n = 3,122) | CNN/DM `acc` (n = 457) |
|---|---:|---:|
| `EleutherAI/pythia-160m` | 0.5102 | 0.3392 |
| `Qwen/Qwen2.5-0.5B` | 0.4571 | 0.0897 |

Both CNN/DM scores are below uniform chance under raw conditional
loglikelihood. Pythia scores slightly above chance on XSum. Qwen scores
below chance on both subsets, with 41 correct pairs on CNN/DM.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks fib --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks fib --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds the `fib` group with conditional loglikelihood accuracy on
  XSum and CNN/DailyMail.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison above matched all 3,579 pairs with zero mismatches.

If other tasks on this dataset are already supported (this is the first
group on this dataset):

* [x] Is the "Main" variant of this task clearly denoted? Yes, `fib`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
