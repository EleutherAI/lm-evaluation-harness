# LogicBench

### Paper

LogicBench tests whether a model can apply a single rule of inference to a
natural-language scenario. The evaluation split covers propositional,
first-order, and non-monotonic logic.
[Paper](https://aclanthology.org/2024.acl-long.739/)

### Citation

```bibtex
@inproceedings{parmar-etal-2024-logicbench,
  title = {{L}ogic{B}ench: Towards Systematic Evaluation of Logical Reasoning Ability of Large Language Models},
  author = {Parmar, Mihir and Patel, Nisarg and Varshney, Neeraj and Nakamura, Mutsumi and Luo, Man and Mashetty, Santosh and Mitra, Arindam and Baral, Chitta},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2024},
  pages = {13679--13707},
  doi = {10.18653/v1/2024.acl-long.739}
}
```

### Groups and Tasks

#### Groups

* `logicbench` is the **Main** group. It runs both LogicBench(Eval) formats
  and reports their scores separately.

#### Tasks

| Task | Format | Questions |
|---|---|---:|
| `logicbench_bqa` | Yes or no QA | 1,520 |
| `logicbench_mcqa` | Multiple-choice QA | 500 |

Both load revision `39b417f30d04870f87bde3c756000b813c27e872` of the
`cogint/LogicBench-v1.0` Hub repository, licensed MIT.
[Pinned release](https://huggingface.co/datasets/cogint/LogicBench-v1.0/tree/39b417f30d04870f87bde3c756000b813c27e872)

### Metrics

* `acc` measures exact match on the extracted final answer.
* `acc_yes` and `acc_no` measure accuracy over the respective BQA gold
  labels.
* `parse_failure` is the fraction of outputs without a valid answer line.
  Such outputs count as incorrect. This is a harness diagnostic.

### Implementation notes

The Hub card points both evaluation splits to MCQA. The loader reads BQA and
MCQA from their separate source directories at the pinned revision. It
flattens the BQA question lists into individual requests and keeps MCQA
choice labels and text in source order. There are 499 four-choice questions
and one five-choice question.

Each request asks for reasoning followed by a separate `Answer:` line and
scores the last complete answer line. Both tasks use greedy generation with a
budget of 192 tokens. The model-specific generation configuration can override
this budget for some Hugging Face checkpoints.
[Tracked harness behavior](https://github.com/EleutherAI/lm-evaluation-harness/pull/5007)

### Relation to published setups

The tasks follow the zero-shot chain-of-thought format and answer labels in
Appendix H.2, with one prompt per format. The paper averages three prompts and
reports results by inference rule. The harness reports document-level
accuracy over the selected split.
[Paper](https://aclanthology.org/2024.acl-long.739.pdf)

### Source alignment

All 2,020 questions matched the corresponding author JSON records, including
the MCQA answer text and label order. The core comparison can be reproduced
from the repository root. The GitHub release uses the filename
`data_instances.json` for both formats.
[Author release](https://github.com/Mihir3009/LogicBench/tree/c014153303c98de4d5f09d41c3a235cd869be5c8/data)

```python
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from lm_eval.tasks import TaskManager

repo = "cogint/LogicBench-v1.0"
revision = "39b417f30d04870f87bde3c756000b813c27e872"
root = Path(snapshot_download(
    repo, repo_type="dataset", revision=revision,
    allow_patterns="data/LogicBench(Eval)/*/*/*/*.json",
))
for name, task in TaskManager().load("logicbench")["tasks"].items():
    subset = name.rsplit("_", 1)[-1].upper()
    pairs = []
    for file in sorted(root.glob(f"data/LogicBench(Eval)/{subset}/*/*/*.json")):
        rule = json.loads(file.read_bytes())
        for sample in rule["samples"]:
            questions = sample["qa_pairs"] if subset == "BQA" else [sample]
            pairs.extend((sample, question) for question in questions)
    for (sample, question), doc in zip(pairs, task.test_docs(), strict=True):
        assert doc["context"] == sample["context"]
        assert doc["question"] == question["question"]
        assert task.doc_to_target(doc) == question["answer"]
        if subset == "MCQA":
            assert doc["labels"] == list(question["choices"])
            assert doc["options"] == list(question["choices"].values())
    print(name, len(pairs))
```

### Baseline results

Both models ran locally in BF16. The fixed pilot takes the first BQA question
for each available label and rule, the first MCQA question for each rule,
and the five-choice MCQA question. All 25 rules are represented in each
format. The full-set and pilot chance figures are computed as `mean(1/k)`.

| Scope | BQA n | BQA chance | MCQA n | MCQA chance |
|---|---:|---:|---:|---:|
| Full release | 1,520 | 0.5000 | 500 | 0.2499 |
| Fixed pilot | 50 | 0.5000 | 26 | 0.2481 |

| Model | BQA `acc` | BQA `acc_yes` | BQA `acc_no` | MCQA `acc` | BQA parse failure | MCQA parse failure |
|---|---:|---:|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.0200 | 0.0000 | 0.0400 | 0.0000 | 0.9400 | 1.0000 |

Both models scored below uniform guessing on the fixed pilot. Pythia
produced zero parseable answers. Qwen produced three parseable BQA answers,
one of them correct, and zero parseable MCQA answers. Output format and
generation length limit what these runs reveal about reasoning.

The pilot uses batch size 1 for Pythia and 8 for Qwen. The reproduction
uses the Qwen chat template and sets the checkpoint's
`max_new_tokens` to `None` in memory so the harness budget takes effect.

```python
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

tasks = TaskManager().load("logicbench")["tasks"]
samples = {}
for name, task in tasks.items():
    first = {}
    extra = []
    for i, doc in enumerate(task.test_docs()):
        rule = (doc["logic_type"], doc["axiom"])
        key = (*rule, doc["answer"]) if name == "logicbench_bqa" else rule
        first.setdefault(key, i)
        if len(doc["labels"]) > 4:
            extra.append(i)
    samples[name] = sorted(set(first.values()) | set(extra))

for pretrained, revision, chat_template, batch_size in [
    ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46", False, 1),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", True, 8),
]:
    model = HFLM(
        pretrained=pretrained, revision=revision, dtype="bfloat16",
        device="cuda:0", batch_size=batch_size,
    )
    model.model.generation_config.max_new_tokens = None
    result = simple_evaluate(
        model=model, tasks=["logicbench"], samples=samples, apply_chat_template=chat_template,
        random_seed=1234, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
    )
    print(pretrained, result["results"])
```

### Changelog

* **1.0** adds LogicBench(Eval) BQA and MCQA with zero-shot generation.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The check compares the questions, prompts, choices, and answer labels with
the published data and prompt format.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `logicbench`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
