# IndoNLI

### Paper

IndoNLI tests natural language inference in Indonesian. A model classifies
the relationship between a premise and a hypothesis as entailment, neutral,
or contradiction. The expert-written test set targets phenomena including
numerical reasoning, idioms, and temporal and spatial reasoning.
[Paper](https://aclanthology.org/2021.emnlp-main.821/)

### Citation

```bibtex
@inproceedings{mahendra-etal-2021-indonli,
  title = {{I}ndo{NLI}: A Natural Language Inference Dataset for {I}ndonesian},
  author = {Mahendra, Rahmad and Aji, Alham Fikri and Louvan, Samuel and Rahman, Fahrurrozi and Vania, Clara},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  year = {2021},
  pages = {10511--10527},
  doi = {10.18653/v1/2021.emnlp-main.821}
}
```

### Groups and Tasks

#### Groups

* `indonli` is the **Main** group. It runs both test sets and reports their
  accuracy separately.

#### Tasks

| Task | Source split | Pairs |
|---|---|---:|
| `indonli_lay` | `test_lay`, lay annotators | 2,201 |
| `indonli_expert` | `test_expert`, expert annotators | 2,984 |

The tasks use the Parquet export at revision
`04d6199b4c75abe02b20f7a85636b9dcbeaeb953` of the `afaji/indonli` Hub
repository. The dataset card lists CC BY-SA 4.0.
[Pinned export](https://huggingface.co/datasets/afaji/indonli/tree/04d6199b4c75abe02b20f7a85636b9dcbeaeb953) ·
[Dataset card](https://huggingface.co/datasets/afaji/indonli/blob/3c976110fc13596004dc36279fc4c453ff2c18aa/README.md)

### Metrics

`acc` is the fraction of premise–hypothesis pairs with the correct
three-way label.

### Implementation notes

Both tasks present the original Indonesian text with the same English
instruction. The harness scores the letters `A`, `B`, and `C`, mapped
to entailment, neutral, and contradiction in the source label order.

### Relation to published setups

The port preserves the two test sets, three NLI labels, and accuracy reported
in the paper. It uses zero-shot letter scoring with causal language models.
The paper evaluates fine-tuned sequence classifiers.
[Paper](https://aclanthology.org/2021.emnlp-main.821.pdf) ·
[Reference experiments](https://github.com/ir-nlp-csui/indonli/tree/7b55d8217cc8417a8268b2ee6ba07bbfb75a4c8b/experiments)

### Source alignment

All 5,185 pairs were checked against the authors' JSONL. The comparison
verified the premise, hypothesis, gold label, and the three scored
continuations for every row. Download `test_lay.jsonl` and
`test_expert.jsonl` from the pinned author release into the working
directory to reproduce the check.
[Author release](https://github.com/ir-nlp-csui/indonli/tree/7b55d8217cc8417a8268b2ee6ba07bbfb75a4c8b/data/indonli)

```python
import json
from pathlib import Path

from lm_eval.tasks import TaskManager

tasks = TaskManager().load("indonli")["tasks"]
labels = {"A": "e", "B": "n", "C": "c"}
for subset in ("lay", "expert"):
    task = tasks[f"indonli_{subset}"]
    path = Path(f"test_{subset}.jsonl")
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    for raw, doc in zip(rows, task.test_docs(), strict=True):
        assert doc["premise"] == raw["premise"]
        assert doc["hypothesis"] == raw["hypothesis"]
        choices = task.doc_to_choice(doc)
        assert choices == list(labels)
        assert labels[choices[task.doc_to_target(doc)]] == raw["label"]
        context = task.fewshot_context(doc=doc, num_fewshot=0)
        assert context.startswith(f"Premise: {raw['premise']}\nHypothesis: {raw['hypothesis']}\n")
        requests = task.construct_requests(doc, context)
        assert [request.args for request in requests] == [(context, " " + label) for label in choices]
    print(subset, len(rows))
```

### Baseline results

Both local BF16 runs cover all 5,185 test pairs with `--seed 1234`.
Every pair has three choices, giving `mean(1/k) = 0.3333` for
uniform guessing on both test sets.

| Model | Lay `acc` (n = 2,201) | Expert `acc` (n = 2,984) |
|---|---:|---:|
| `EleutherAI/pythia-160m` | 0.3671 | 0.3505 |
| `Qwen/Qwen2.5-0.5B` | 0.5920 | 0.4712 |

Both models scored above uniform guessing on both test sets. Qwen was
25.9 percentage points above chance on the lay set and 13.8 points above
chance on the expert set.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks indonli --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks indonli --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot IndoNLI on both public test sets.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The check above reproduces the source-label and continuation comparison on
both test sets.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `indonli`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
