# WANLI

### Paper

WANLI is a three-way natural language inference benchmark. The sentence
pairs were generated from reasoning patterns in MultiNLI and then
reviewed and labeled by human annotators.
[Paper](https://aclanthology.org/2022.findings-emnlp.508/)

### Citation

```bibtex
@inproceedings{liu-etal-2022-wanli,
  title = {{WANLI}: Worker and {AI} Collaboration for Natural Language Inference Dataset Creation},
  author = {Liu, Alisa and Swayamdipta, Swabha and Smith, Noah A. and Choi, Yejin},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2022},
  year = {2022},
  pages = {6826--6847},
  doi = {10.18653/v1/2022.findings-emnlp.508}
}
```

### Groups and Tasks

#### Tasks

* `wanli` is the **Main** task. It evaluates all 5,000 pairs
  in the public test set.

The task uses `test.jsonl` from the authors' `alisawuffles/WANLI` dataset
at revision `61c95318fd71c55b6ba355d76253254615f387ec`. The dataset is
available under CC BY 4.0.
[Pinned data](https://huggingface.co/datasets/alisawuffles/WANLI/tree/61c95318fd71c55b6ba355d76253254615f387ec) ·
[License](https://creativecommons.org/licenses/by/4.0/)

### Metrics

`acc` is the fraction of pairs assigned the correct inference label,
entailment, neutral, or contradiction.

### Implementation notes

The prompt presents the premise, hypothesis, and three labels. The
harness scores `A` for entailment, `B` for neutral, and `C` for
contradiction by conditional log-likelihood.

### Relation to published setups

This task evaluates the authors' WANLI test pairs using zero-shot
letter scoring. The paper primarily studies the performance of models
trained on WANLI and their transfer to other benchmarks.
[Reference implementation](https://github.com/alisawuffles/wanli/tree/17190b51baeeea50314e1320563d87a64c630c14)

### Source alignment

All 5,000 IDs, premises, hypotheses, gold labels, and scored requests
were checked against the authors' test JSONL. Save the linked file
as `test.jsonl` to repeat the check.
[Author test file](https://huggingface.co/datasets/alisawuffles/WANLI/resolve/61c95318fd71c55b6ba355d76253254615f387ec/test.jsonl)

```python
import json
from pathlib import Path

from lm_eval.tasks import TaskManager

task = TaskManager().load("wanli")["tasks"]["wanli"]
rows = [json.loads(line) for line in Path("test.jsonl").read_bytes().splitlines() if line.strip()]
labels = ["entailment", "neutral", "contradiction"]
choices = ["A", "B", "C"]
for raw, doc in zip(rows, task.test_docs(), strict=True):
    fields = ("id", "premise", "hypothesis", "gold")
    assert all(raw[key] == doc[key] for key in fields)
    assert task.doc_to_choice(doc) == choices
    assert task.doc_to_target(doc) == labels.index(raw["gold"])
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context == (
        f"Premise: {raw['premise']}\nHypothesis: {raw['hypothesis']}\n\n"
        "What is the relationship of the hypothesis to the premise?\n"
        "A. Entailment\nB. Neutral\nC. Contradiction\nAnswer:"
    )
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (context, " " + choice) for choice in choices
    ]
assert len(rows) == 5000
print(len(rows))
```

### Baseline results

Both local BF16 runs covered all 5,000 test pairs and used `--seed 1234`.
Three choices per pair give `mean(1/k) = 0.3333` accuracy under
uniform guessing.

| Model | Test `acc` (n = 5,000) |
|---|---:|
| `EleutherAI/pythia-160m` | 0.3716 |
| `Qwen/Qwen2.5-0.5B` | 0.4286 |

Always selecting neutral, the majority label, gives 0.4794 accuracy.
Pythia selected entailment for 4,999 of the 5,000 examples.
Qwen assigned every example to entailment or contradiction.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks wanli --device cuda:0 --batch_size 16 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks wanli --device cuda:0 --batch_size 4 --seed 1234
```

### Changelog

* **1.0** adds zero-shot WANLI evaluation.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The comparison above checks the full test set against the authors' release.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `wanli`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
