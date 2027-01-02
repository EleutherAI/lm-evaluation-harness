# Adversarial Math Word Problem Generation

Can a model solve a problem after its numbers change? [Xie et al. (Findings of EMNLP 2024)](https://aclanthology.org/2024.findings-emnlp.292/) count a problem as robust only when the model solves **every** tested variant. Each task uses 100 original problems from the [published release](https://github.com/ruoyuxie/adversarial_mwps_generation/tree/0caf921a06a03dde51fa738a2a8b3106d25b74d8/data/experimental_data/generated_adversarial_examples). The full unedited [GSM8K](../gsm8k/README.md) benchmark is separate.

## Tasks

| Tag | Edits per original | What changes |
| --- | ---: | --- |
| `adversarial_mwp_m1` | 100 | M1 allows a broad range of numbers. |
| `adversarial_mwp_m2` | 100 | M2 constrains digit counts, with an exception for single digits. |
| `adversarial_mwp_m3` | 100 | M3, the main method, also constrains numerical scale to preserve difficulty. |
| `adversarial_mwp_m3_mini` | 1 | The pilot uses the first M3 edit in release order. |

Each tag runs both sources. Append `_gsm8k` or `_multiarith` for one task, e.g. `adversarial_mwp_m3_gsm8k`. The `adversarial_mwp` tag runs all six full tasks and reports them separately. Version 1 moves the previous one-edit M3 evaluation to the mini tag and changes answer extraction.

## Run

The following example uses Qwen2.5-0.5B-Instruct. The [reference prompt](https://github.com/ruoyuxie/adversarial_mwps_generation/blob/0caf921a06a03dde51fa738a2a8b3106d25b74d8/attack/utils.py#L19-L31) is zero-shot with up to 512 new tokens. This example applies the chat template and decodes greedily. The authors' Hugging Face code samples at temperature 0.1 on plain text. Qwen was not a Table 1 model.

```sh
lm-eval run --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct revision=7ae557604adf67be50417f59c2c2f167def9a775 dtype=float16 \
  --device cuda:0 --batch_size 12 --apply_chat_template \
  --tasks adversarial_mwp_m3_mini --log_samples --output_path results/mini
```

Mini makes 400 requests. With `--limit 2`, each selected task evaluates two **whole problems**, including their edits. Each question gets its own prompt. A full document has 101 requests. Running all six tasks together makes 60,600 requests on a cold cache.

To reuse the 200 original predictions across methods, run the tags in sequence. With a fresh cache this takes 60,200 generations. Rerun the loop to resume. Use a separate cache prefix for each model, revision, chat template, generation setup and execution environment. The cache keys cover the prompt and generation arguments only. Keep the rank layout fixed when resuming distributed runs.

```sh
for method in m1 m2 m3; do
  lm-eval run --model hf \
    --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct revision=7ae557604adf67be50417f59c2c2f167def9a775 dtype=float16 \
    --device cuda:0 --batch_size 12 --apply_chat_template \
    --tasks "adversarial_mwp_${method}" --use_cache results/qwen-fp16-chat \
    --log_samples --output_path "results/${method}"
done
```

Logs retain the release key (`doc.problem_index`) and source ID (`doc.orig_index`). The first entries of `doc.questions`, `doc.answers` and `filtered_resps` are the original. Entry `j + 1` is the zero-based edit `j`. Use the task name, release key and entry index to identify a response. GSM8K keys have gaps. All entries count, including edits that preserve the target.

MultiArith M3 has 97 pairs of identical prompts across different problems. A response cache can reuse the last saved output for both on replay. Keep the original sample logs for exact rescoring, especially when outputs can vary with batching. If you previously cached the pilot's preprocessed requests with `--cache_requests`, use `--cache_requests refresh` before running full M3.

## Scoring

The parser looks for final-answer markers, `####` or LaTeX boxes, then ordinary answer cues, then the last sentence or line. It can separate a result from a later qualifier such as “36 miles in 2 hours”. It also recognizes simple number words from zero to nineteen after an explicit answer cue. Selection uses the completion alone. Missing, ambiguous or conflicting answers at the selected priority count as incorrect. This heuristic can miss unusual wording or incomplete generations.

Signed quantities, grouped thousands, decimals and fractions are compared as rational numbers rounded to two decimal places with ties to even. This handles small floating-point residuals in the release and preserves large integer targets. All targets come from the release, including M1 examples with very large values or unrealistic percentages.

All harness scores are fractions. Report them as percentages for comparison with [Equations 3–6 and Tables 1–2](https://aclanthology.org/2024.findings-emnlp.292.pdf#page=5).

| Metric | Definition |
| --- | --- |
| `original_acc` (OA) | Fraction of originals solved. |
| `attack_acc` (AA) | Fraction of problems with all edits solved, regardless of the original prediction. |
| `asr` | (OA − AA) / OA. Negative values are retained. |
| `asr@k` | Same formula on the first *k* released edits, for 1, 5, 10, 25, 50 and 100 in full tasks. Mini's `asr` uses one edit. |
| `variant_acc`, `variant_error_rate` | Mean per-problem fraction of correct and incorrect edits, respectively. Table 2 reports the latter for M3. |
| `correct_to_wrong`, `wrong_to_correct` | Fractions of **all** problems that go from a correct original to any failed edit, or from an incorrect original to all edits correct. |
| `conditional_asr` | Fraction of **correct originals** with any failed edit. |

When OA is zero, both ASR and conditional ASR are undefined (`N/A`). A recovery offsets a loss in ASR but has no effect on conditional ASR. Ratio metrics sum their numerators and denominators across problems and ranks before division.

### Reference parser comparison

To rescore a single task's saved samples without inference, pass its task name and one JSONL path. If the glob matches multiple runs, select one file explicitly. The [released parser](https://github.com/ruoyuxie/adversarial_mwps_generation/blob/0caf921a06a03dde51fa738a2a8b3106d25b74d8/attack/clean_output.py) takes the last unsigned numeric match and uses floating-point rounding. Both modes read completions alone. The original script reads a file containing the prompt as well, which can contribute a number when the response has none.

```sh
python - adversarial_mwp_m3_gsm8k results/m3/*/samples_adversarial_mwp_m3_gsm8k_*.jsonl <<'PY'
import json
import sys
from lm_eval.tasks import TaskManager
from lm_eval.tasks.adversarial_mwp.scoring import reference_correct
from lm_eval.tasks.adversarial_mwp.task import process_results

_, name, path = sys.argv
task = TaskManager().load([name])["tasks"][name]
with open(path, encoding="utf-8") as log:
    rows = [process_results(s["doc"], s["filtered_resps"], scorer=reference_correct)
            for s in map(json.loads, log)]
print({key: agg([r[key] for r in rows]) for key, agg in task.aggregation().items()})
PY
```

## Task validity checklist

- [x] Cited the published benchmark, pinned the data and described all variants.
- [x] Compared all prompts and targets with the reference. To repeat, use `--model dummy --tasks adversarial_mwp --log_samples --output_path check` without a chat template. Look up each `doc.problem_index` in the corresponding JSON. Compare `doc.answers` numerically with the targets in `Originals` and the selected array. Apply the authors' `generate_prompt` to each question and compare with `arguments.gen_args_<i>.arg_0` in order.
- [x] Tested grouping, scoring, prefix budgets and aggregation with `python -m pytest tests/test_adversarial_mwp*.py`.
