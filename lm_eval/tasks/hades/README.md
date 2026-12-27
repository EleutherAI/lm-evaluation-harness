# HaDes

### Paper

HaDes evaluates hallucination detection at the level of a marked span.
Annotators labeled spans in perturbed English Wikipedia passages for factual
and contextual consistency.
[Paper](https://aclanthology.org/2022.acl-long.464/)

### Citation

```bibtex
@inproceedings{liu-etal-2022-token,
  title = {A Token-level Reference-free Hallucination Detection Benchmark for Free-form Text Generation},
  author = {Liu, Tianyu and Zhang, Yizhe and Brockett, Chris and Mao, Yi and Sui, Zhifang and Chen, Weizhu and Dolan, Bill},
  booktitle = {Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year = {2022},
  pages = {6723--6737},
  doi = {10.18653/v1/2022.acl-long.464}
}
```

### Groups and Tasks

#### Groups

* `hades` is the **Main** group. It runs both context settings and reports
  metrics separately for each.

#### Tasks

| Task | Context |
|---|---|
| `hades_offline` | Full passage, including the text after the target span |
| `hades_online` | Passage through the end of the target span |

Both tasks evaluate the 1,000 labeled validation rows. The public test file
uses `-1` as a placeholder in all 1,200 label fields. The validation file is
pinned to revision `6b3821b0e765c349cbf3c3285b618312635e5af7` of the
`tasksource/wiki-hades` Hub repository. The mirror lists Apache-2.0 and
the authors' repository lists MIT.
[Pinned release](https://huggingface.co/datasets/tasksource/wiki-hades/tree/6b3821b0e765c349cbf3c3285b618312635e5af7) ·
[Author repository](https://github.com/microsoft/HaDes/blob/6fe5321a64adafe1f7b29ca774982075753c8ea1/LICENSE)

### Metrics

* `acc` is the fraction of correct span labels.
* `g_mean` is the geometric mean of class recalls.
* `precision_*`, `recall_*`, and `f1_*` report the corresponding
  metrics for each label.
* `roc_auc` uses the hallucination probability obtained by normalizing the
  two label loglikelihoods.
* `brier` is the mean squared error of that probability against the binary
  label. This is the quantity called BSS in the reference code.

### Implementation notes

The adapter preserves the source `===` span markers and uses the inclusive
end index in `replaced_ids` for the online cutoff. Both prompts use the same
English classification instruction and the same two answer letters.

### Relation to published setups

The two tasks preserve the offline and online context boundaries defined
by the paper. This port uses zero-shot letter scoring and the public labeled
validation split. The published tables report trained detectors and the
authors' test-set results.
[Paper](https://aclanthology.org/2022.acl-long.464.pdf) ·
[Reference implementation](https://github.com/microsoft/HaDes/tree/6fe5321a64adafe1f7b29ca774982075753c8ea1/baselines)

### Source alignment

The validation file matches the authors' downloadable `valid.txt` byte for
byte. For each setting, the test below checks the raw label, the marked span,
the available context, and the two scored continuations on every row. The
metric outputs were also checked against the reference scoring definitions.
[Author release](https://github.com/microsoft/HaDes#download)

```python
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from lm_eval.tasks import TaskManager

tasks = TaskManager().load("hades")["tasks"]
for name, task in tasks.items():
    path = hf_hub_download(
        task.config.dataset_path,
        "valid.jsonl",
        repo_type="dataset",
        revision=task.config.dataset_kwargs["revision"],
    )
    rows = [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]
    for raw, doc in zip(rows, task.validation_docs(), strict=True):
        assert raw == doc
        start, end = raw["replaced_ids"]
        words = raw["replaced"].split()
        assert words[start].startswith("===") and words[end].endswith("===")
        expected = " ".join(words[: end + 1] if name == "hades_online" else words)
        context = task.fewshot_context(doc=doc, num_fewshot=0)
        assert f"\n\nText: {expected}\n\n" in context
        assert task.doc_to_target(doc) == raw["hallucination"]
        requests = task.construct_requests(doc, context)
        assert [request.args for request in requests] == [(context, " A"), (context, " B")]
    print(name, len(rows))
```

### Baseline results

Each local BF16 run covers both settings on all 1,000 labeled validation
rows with `--seed 1234`. Both settings have two options on every row, giving
`mean(1/k) = 0.5000` for uniform guessing.

| Model | Setting | `acc` | `g_mean` | `brier` | `roc_auc` |
|---|---|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | Offline | 0.5130 | 0.0000 | 0.2984 | 0.4869 |
| `EleutherAI/pythia-160m` | Online | 0.5130 | 0.0000 | 0.3222 | 0.5015 |
| `Qwen/Qwen2.5-0.5B` | Offline | 0.4890 | 0.4364 | 0.2605 | 0.4847 |
| `Qwen/Qwen2.5-0.5B` | Online | 0.4540 | 0.4380 | 0.2681 | 0.4266 |

| Model | Setting | P (not halluc.) | R (not halluc.) | F1 (not halluc.) | P (halluc.) | R (halluc.) | F1 (halluc.) |
|---|---|---:|---:|---:|---:|---:|---:|
| `EleutherAI/pythia-160m` | Offline | 0.5130 | 1.0000 | 0.6781 | 0.0000 | 0.0000 | 0.0000 |
| `EleutherAI/pythia-160m` | Online | 0.5130 | 1.0000 | 0.6781 | 0.0000 | 0.0000 | 0.0000 |
| `Qwen/Qwen2.5-0.5B` | Offline | 0.5038 | 0.2612 | 0.3440 | 0.4837 | 0.7290 | 0.5815 |
| `Qwen/Qwen2.5-0.5B` | Online | 0.4550 | 0.3255 | 0.3795 | 0.4534 | 0.5893 | 0.5125 |

Pythia labeled every span as not hallucinated, giving the 0.5130
majority-class accuracy in both settings. Qwen used both labels and scored
below the 0.5000 uniform guessing accuracy in both settings.

```shell
lm_eval --model hf \
  --model_args pretrained=EleutherAI/pythia-160m,revision=50f5173d932e8e61f858120bcb800b97af589f46,dtype=bfloat16 \
  --tasks hades --device cuda:0 --batch_size 1 --seed 1234

lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=bfloat16 \
  --tasks hades --device cuda:0 --batch_size 1 --seed 1234
```

### Changelog

* **1.0** adds offline and online zero-shot HaDes detection.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

The source comparison checks the reference span boundaries and both input
settings against all public labeled validation records.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted? Yes, `hades`.
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates? See "Groups and Tasks".
* [x] Have you noted which, if any, published evaluation setups are matched by this variant? See "Relation to published setups".
