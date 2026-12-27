# WinoDict

### Paper

WinoDict measures whether a model can use the definition of a synthetic word
to resolve coreference. It adapts Winograd and WinoGrande sentence pairs by
replacing the word that distinguishes the correct referent with a newly coined
word. [Paper](https://aclanthology.org/2023.eacl-main.7/)

### Citation

```bibtex
@inproceedings{eisenschlos-etal-2023-winodict,
  title = {{W}ino{D}ict: Probing language models for in-context word acquisition},
  author = {Eisenschlos, Julian Martin and Cole, Jeremy R. and Liu, Fangyu and Cohen, William W.},
  booktitle = {Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics},
  year = {2023},
  pages = {94--102},
  doi = {10.18653/v1/2023.eacl-main.7}
}
```

### Groups and Tasks

#### Tasks

* `winodict` is the **Main** task. It reports one accuracy over the test set,
  which contains 180 Winograd and 316 WinoGrande examples.

The test split is pinned to revision
`c04c8161fd151b4313a010e0f6a71b95dc0f67c9` of the `tasksource/winodict` Hub
repository, licensed CC BY 4.0. It corresponds to the fifth synthetic-word
set in the CSV release. [Pinned dataset](https://huggingface.co/datasets/tasksource/winodict/tree/c04c8161fd151b4313a010e0f6a71b95dc0f67c9)

### Metrics

`acc` is the fraction of questions for which the candidate context with the
higher conditional loglikelihood for the shared suffix has the correct
referent.

### Implementation notes

The adapter splits the source sentence at its blank. It appends each option
to the prefix to build two contexts for the harness's multiple-input
`multiple_choice` path. For both contexts it scores the same continuation,
formed from the original sentence suffix, a space, and the word definition.
The join at the blank preserves source spacing and punctuation, including
when punctuation immediately follows the blank.

### Relation to published setups

The task follows the definition-suffix scoring rule in §2.3 of the paper and
uses the zero-shot setting. The paper also evaluates few-shot prompts and
reports separate results for each source benchmark. The harness reports one
accuracy over the pinned test split. [Paper](https://aclanthology.org/2023.eacl-main.7.pdf)

### Source alignment

The scoring fields on all 496 test rows matched the two test CSV files in the
Hub release. The Parquet test split has null IDs for the 180 Winograd rows,
so the check joins on sentence, definition, options, and label and verifies
the full remaining row. It then checks both loglikelihood requests for each
row. The authors' code documents dataset generation.
[Data construction code](https://github.com/google-research/language/tree/master/language/wino_dict)

```python
import csv

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

task = TaskManager().load("winodict")["tasks"]["winodict"]
def scoring_fields(row):
    return tuple(row[key] for key in ("sentence", "definition", "option1", "option2", "label"))


source = {}
for subset in ("winograd", "winogrande"):
    path = hf_hub_download(
        task.config.dataset_path,
        f"{subset}_prob5_of_5_test.csv",
        repo_type="dataset",
        revision=task.config.dataset_kwargs["revision"],
    )
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            row["label"] = int(row["label"])
            key = scoring_fields(row)
            assert key not in source
            source[key] = row

for doc in task.test_docs():
    raw = source.pop(scoring_fields(doc))
    assert doc["id"] in (None, raw["id"])
    assert doc == (raw | {"id": doc["id"]})
    assert task.doc_to_text(doc) == raw["label"]
    prefix, suffix = raw["sentence"].split("_")
    contexts = task.fewshot_context(doc=doc, num_fewshot=0)
    requests = task.construct_requests(doc, contexts)
    assert [request.args for request in requests] == [
        (prefix + raw[option], suffix + " " + raw["definition"])
        for option in ("option1", "option2")
    ]
assert not source
```

### Baseline results

Both local BF16 runs cover the entire pinned test split with `--seed 1234`.
The 496 questions each have two options, giving `mean(1/k) = 0.5000` for
uniform guessing.

| Model | `acc` (n = 496) |
|---|---:|
| `EleutherAI/pythia-160m` | 0.4960 |
| `Qwen/Qwen2.5-0.5B` | 0.5282 |

Pythia scores 0.4 percentage points below uniform chance, and Qwen scores
2.8 points above it on this test set.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks winodict --device cuda:0 --batch_size 1 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks winodict --device cuda:0 --batch_size 1 --seed 1234
```

### Changelog

* **1.0** adds zero-shot WinoDict with definition-suffix scoring.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The paper defines the scoring rule and the authors publish the dataset
construction code. The check above compares all actual harness requests
against the labeled CSV files at the pinned revision.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `winodict`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
