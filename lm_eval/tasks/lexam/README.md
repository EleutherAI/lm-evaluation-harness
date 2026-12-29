# LEXam

### Paper

LEXam evaluates legal reasoning using university law exams in English
and German. This task covers the four-choice questions.
[Paper](https://arxiv.org/abs/2505.12864) ·
[Project](https://lexam-benchmark.github.io/)

### Citation

```bibtex
@inproceedings{fan2026lexam,
  title = {{LEXam}: Benchmarking Legal Reasoning on 340 Law Exams},
  author = {Fan, Yu and Ni, Jingwei and Merane, Jakob and Tian, Yang and
            Hermstrüwer, Yoan and Huang, Yinya and Akhtar, Mubashara and
            Salimbeni, Etienne and Geering, Florian and Dreyer, Oliver and
            Brunner, Daniel and Leippold, Markus and Sachan, Mrinmaya and
            Stremitzer, Alexander and Engel, Christoph and Ash, Elliott
            and Niklaus, Joel},
  booktitle = {International Conference on Learning Representations},
  year = {2026}
}
```

### Groups and Tasks

#### Tasks

* `lexam_mcq_4` is the **Main** task. It evaluates all 1,655 questions
  in the `mcq_4_choices` test configuration, with 619 English questions
  and 1,036 German questions.

The task uses `LEXam-Benchmark/LEXam` at revision
`31e57ae395f92ed7284a4c28d278c55da892b898`. The dataset is available
under CC BY 4.0.
[Pinned data](https://huggingface.co/datasets/LEXam-Benchmark/LEXam/tree/31e57ae395f92ed7284a4c28d278c55da892b898) ·
[Author data license](https://github.com/LEXam-Benchmark/LEXam/blob/64f2e548a4a84b6154be3498dd5fed8966990bca/LICENSE_DATA)

### Metrics

`acc` is the fraction of questions assigned the author's gold option.

### Implementation notes

The prompt includes the course and retains the question and options in
source order. It applies the reference prompt's Swiss-law default when
the course and question give no other jurisdiction. The harness scores
`A` through `D` by conditional log-likelihood.

### Relation to published setups

The task uses the four-choice test questions and accuracy metric from
the paper. The reference implementation extracts the selected letter
from a generated answer. The harness scores the four letters zero-shot.
[Reference implementation](https://github.com/LEXam-Benchmark/LEXam/blob/64f2e548a4a84b6154be3498dd5fed8966990bca/lighteval/community_tasks/lexam_mcq_evals.py)

### Source alignment

All 1,655 IDs, questions, ordered choices, gold indices, and scored
requests were checked against the authors' Parquet file. Save it as
`test.parquet` to rerun the comparison.
[Author test file](https://huggingface.co/datasets/LEXam-Benchmark/LEXam/resolve/31e57ae395f92ed7284a4c28d278c55da892b898/mcq_4_choices/test-00000-of-00001.parquet)

```python
from ast import literal_eval

import pyarrow.parquet as pq
from lm_eval.tasks import TaskManager

name = "lexam_mcq_4"
task = TaskManager().load(name)["tasks"][name]
rows = pq.read_table("test.parquet").to_pylist()
letters = list("ABCD")
for raw, doc in zip(rows, task.test_docs(), strict=True):
    fields = ("id", "question", "choices", "gold", "course")
    assert all(doc[key] == raw[key] for key in fields)
    assert task.doc_to_choice(doc) == letters
    assert task.doc_to_target(doc) == raw["gold"]
    options = "\n".join(
        f"{letter}. {choice}"
        for letter, choice in zip(letters, literal_eval(raw["choices"]), strict=True)
    )
    context = task.fewshot_context(doc=doc, num_fewshot=0)
    assert context == (
        f"Course: {raw['course']}\n"
        "Assume Swiss law unless the course or question indicates another jurisdiction.\n"
        "Choose the one correct option.\n\n"
        f"{raw['question']}\n\n{options}\nAnswer:"
    )
    requests = task.construct_requests(doc, context)
    assert [request.args for request in requests] == [
        (context, " " + letter) for letter in letters
    ]
assert len(rows) == 1655
print(len(rows))
```

### Baseline results

Both local BF16 runs used the full 1,655-question test set and
`--seed 1234`. The longest prompt was 2,258 tokens under both Qwen
tokenizers. Every question has four choices, so
`mean(1/k) = 0.2500` under uniform guessing.

| Model | Test `acc` (n = 1,655) |
|---|---:|
| `Qwen/Qwen2.5-0.5B` | 0.2471 |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.2574 |

```shell
lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks lexam_mcq_4 --device cuda:0 --batch_size 2 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,revision=7ae557604adf67be50417f59c2c2f167def9a775,dtype=bfloat16 \
  --tasks lexam_mcq_4 --device cuda:0 --batch_size 2 --seed 1234
```

### Changelog

* **1.0** adds zero-shot evaluation of LEXam's four-choice test set.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison above verifies the full four-choice test set.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `lexam_mcq_4`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
