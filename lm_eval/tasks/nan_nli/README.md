# NaN-NLI

### Paper

NaN-NLI tests natural language inference on sentences with sub-clausal
negation. It pairs each premise with hypotheses that change features such as
negator placement or quantification, then labels each hypothesis as entailed,
neutral, or contradictory. [Paper](https://aclanthology.org/2022.aacl-main.65/)

### Citation

```bibtex
@inproceedings{truong-etal-2022-another,
  title = {Not another Negation Benchmark: The {N}a{N}-{NLI} Test Suite for Sub-clausal Negation},
  author = {Truong, Hung Thinh and Otmakhova, Yulia and Baldwin, Timothy and Cohn, Trevor and Lau, Jey Han and Verspoor, Karin},
  booktitle = {Proceedings of the 2nd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 12th International Joint Conference on Natural Language Processing},
  year = {2022},
  pages = {883--894},
  doi = {10.18653/v1/2022.aacl-main.65}
}
```

### Groups and Tasks

#### Tasks

* `nan_nli` is the **Main** task. It evaluates all 258 premise–hypothesis
  pairs across 48 premises and computes the paper's three evaluation settings
  from the same label predictions.

The diagnostic CSV is pinned to revision
`bb4424259da93902b3ec2ece55a744f23d0793d0` of the `joey234/nan-nli` Hub
repository, licensed CC BY-SA 4.0. The Hub exposes its single CSV as `train`.
The harness uses that split for evaluation.
[Pinned dataset](https://huggingface.co/datasets/joey234/nan-nli/tree/bb4424259da93902b3ec2ece55a744f23d0793d0)

### Metrics

* `acc` is three-way accuracy per pair, as in the reference script.
* `f1_weighted` is the Standard setting's support-weighted F1 over entailment,
  neutral, and contradiction.
* `binary_f1` is support-weighted F1 after mapping neutral and contradiction
  to non-entailment in both predictions and gold labels.
* `strict_acc` is the fraction of premises for which every hypothesis gets
  the correct three-way prediction. It weights each premise equally.

### Implementation notes

The prompt presents the premise and hypothesis with the three NLI labels.
The harness scores their answer letters by conditional loglikelihood. The
aggregation uses the resulting three-way predictions for all four metrics.

### Relation to published setups

The task implements the Standard, Binary, and Strict scoring settings defined
in §4.1. It uses zero-shot letter scoring with causal language models. The
paper evaluates classifiers fine-tuned on MNLI and NegNLI.
[Paper](https://aclanthology.org/2022.aacl-main.65.pdf) ·
[Reference evaluator](https://github.com/joey234/nan-nli/blob/1f84029a53940b675b62ab2b60980d4cae26eb78/nli_infer.py)

### Source alignment

The Hub CSV matches the authors' repository copy byte for byte. The check
compared the premise, hypothesis, and gold label for every row, inspected the
three scored continuations, and replayed the weighted F1 and premise-level
aggregation using fixed test predictions.
[Author CSV](https://github.com/joey234/nan-nli/blob/1f84029a53940b675b62ab2b60980d4cae26eb78/data/nan.csv)

```python
import csv

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

task = TaskManager().load("nan_nli")["tasks"]["nan_nli"]
path = hf_hub_download(
    task.config.dataset_path,
    "nan.csv",
    repo_type="dataset",
    revision=task.config.dataset_kwargs["revision"],
)
labels = {"A": "entailment", "B": "neutral", "C": "contradiction"}
with open(path, encoding="utf-8-sig", newline="") as handle:
    for raw, doc in zip(csv.DictReader(handle), task.test_docs(), strict=True):
        assert all(doc[key] == raw[key] for key in ("premise", "hypothesis", "label"))
        context = task.fewshot_context(doc=doc, num_fewshot=0)
        assert context.startswith(f"Premise: {raw['premise']}\nHypothesis: {raw['hypothesis']}\n")
        choices = task.doc_to_choice(doc)
        assert choices == list(labels)
        assert labels[choices[task.doc_to_target(doc)]] == raw["label"]
        requests = task.construct_requests(doc, context)
        assert [request.args for request in requests] == [(context, " " + label) for label in choices]
```

### Baseline results

Both local BF16 runs cover all 258 pairs and 48 premises with `--seed 1234`.
The three choices per pair give uniform guessing accuracy
`mean(1/k) = 0.3333`. Independent guesses within each premise give
0.0404 expected `strict_acc`, computed by averaging the product of
the per-pair chances within each premise.

| Model | `acc` (n = 258) | `f1_weighted` | `binary_f1` | `strict_acc` (n = 48) |
|---|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | 0.3760 | 0.2055 | 0.2055 | 0.0417 |
| `Qwen/Qwen2.5-0.5B` | 0.5465 | 0.4947 | 0.6719 | 0.1042 |

Pythia predicted entailment on all 258 pairs. Qwen scored 0.5465 against
0.3333 uniform chance and split its predictions evenly between entailment
and contradiction.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks nan_nli --device cuda:0 --batch_size 1 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks nan_nli --device cuda:0 --batch_size 1 --seed 1234
```

### Changelog

* **1.0** adds zero-shot NaN-NLI with Standard, Binary, and Strict metrics.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source alignment check above uses the same diagnostic CSV as the
reference evaluator and checks the harness label mapping on every pair.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `nan_nli`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
