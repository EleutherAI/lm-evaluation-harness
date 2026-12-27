# SciTail

### Paper

SciTail is a textual entailment benchmark derived from science questions.
The hypotheses state the correct answers. The premises are sentences
retrieved from a web corpus and annotated for whether they support the
hypothesis.
[Paper](https://ai2-website.s3.amazonaws.com/team/ashishs/scitail-aaai2018.pdf)

### Citation

```bibtex
@inproceedings{khot2018scitail,
  title = {{SciTail}: A Textual Entailment Dataset from Science Question Answering},
  author = {Khot, Tushar and Sabharwal, Ashish and Clark, Peter},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2018},
  volume = {32},
  number = {1},
  pages = {5189--5197},
  doi = {10.1609/aaai.v32i1.12022}
}
```

### Groups and Tasks

#### Tasks

* `scitail` is the **Main** task. It evaluates 2,126 premise–hypothesis
  pairs on the public test split.

The task uses `snli_format` at revision
`0cc4353235b289165dfde1c7c5d1be983f99ce44` of the `allenai/scitail` Hub
repository. The dataset is licensed Apache-2.0.
[Pinned data](https://huggingface.co/datasets/allenai/scitail/tree/0cc4353235b289165dfde1c7c5d1be983f99ce44) ·
[Data card](https://papers.neurips.cc/paper_files/paper/2022/file/a583d2197eafc4afdd41f5b8765555c5-Supplemental-Datasets_and_Benchmarks.pdf#page=45)

### Metrics

`acc` is the fraction of pairs assigned the correct binary label,
neutral or entailment.

### Implementation notes

Each prompt presents the supplied premise and hypothesis. The harness scores
`A` for neutral and `B` for entailment by conditional loglikelihood. It
uses the retrieved sentence already included in the source record.

### Relation to published setups

The task preserves the evaluation examples, labels, and accuracy metric used
in the paper. The paper evaluates trained entailment models. The harness
uses zero-shot letter scoring.
[Reference implementation](https://github.com/allenai/scitail/tree/2e57f46a4620d50e85323c4a642114426db67393)

### Source alignment

All 2,126 premises, hypotheses, gold labels, and scored continuations were
checked against the author's SNLI-format test file. Download
`SciTailV1.1.zip` into the working directory to reproduce the comparison.
[Author release](https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip)

```python
import json
from zipfile import ZipFile

from lm_eval.tasks import TaskManager

task = TaskManager().load("scitail")["tasks"]["scitail"]
with ZipFile("SciTailV1.1.zip") as archive:
    source = archive.read("SciTailV1.1/snli_format/scitail_1.0_test.txt")
rows = [json.loads(line) for line in source.splitlines() if line.strip()]
labels = {"A": "neutral", "B": "entailment"}
for raw, doc in zip(rows, task.test_docs(), strict=True):
    assert all(doc[key] == raw[key] for key in ("sentence1", "sentence2", "gold_label"))
    choices = task.doc_to_choice(doc)
    assert choices == list(labels)
    assert labels[choices[task.doc_to_target(doc)]] == raw["gold_label"]
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context.startswith(f"Premise: {raw['sentence1']}\nHypothesis: {raw['sentence2']}\n")
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [(context, " " + label) for label in choices]
print(len(rows))
```

### Baseline results

Both local BF16 runs cover all 2,126 test pairs with `--seed 1234`.
Every pair has two choices, giving `mean(1/k) = 0.5000` for uniform guessing.

| Model | Test `acc` (n = 2,126) |
|---|---:|
| `EleutherAI/pythia-160m` | 0.6025 |
| `Qwen/Qwen2.5-0.5B` | 0.4746 |

Neutral is the majority label, giving an accuracy of 0.6040 if selected
for every pair. Pythia scored close to that baseline. Qwen scored below
uniform guessing on this test set.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks scitail --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks scitail --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot SciTail textual entailment.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison above checks all labeled test pairs against the
authors' release.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `scitail`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
