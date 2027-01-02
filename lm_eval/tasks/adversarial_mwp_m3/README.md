# Adversarial Math Word Problem Generation

Does a model still solve a problem after its numbers change? Two accuracy scores can hide losses on some questions and gains on others. These tasks track both transitions on the same pairs.

## Tasks

The `adversarial_mwp_m3` tag runs both tasks and reports them separately.

| Task | Source | Pairs |
| --- | --- | ---: |
| `adversarial_mwp_m3_gsm8k` | GSM8K | 100 |
| `adversarial_mwp_m3_multiarith` | MultiArith | 100 |

This is a **one-edit pilot** using the [released examples](https://github.com/ruoyuxie/adversarial_mwps_generation/tree/0caf921a06a03dde51fa738a2a8b3106d25b74d8/data/experimental_data/generated_adversarial_examples) from Xie, Huang, Wang and Dhingra, [Adversarial Math Word Problem Generation](https://aclanthology.org/2024.findings-emnlp.292/) (Findings of EMNLP 2024). The paper's main generation method, M3, constrains numerical changes to keep problem difficulty similar. The paper evaluates success across 100 variants per original. Its attack success rate and the results here are not directly comparable.

Each document pairs `Originals` with `M3[0]` from the same record. All pairs are retained, including three in GSM8K and five in MultiArith where the edit leaves the correct answer unchanged. For the full unedited GSM8K benchmark, see [gsm8k](../gsm8k/README.md).

## Run

```sh
lm-eval run --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct \
  --tasks adversarial_mwp_m3 --apply_chat_template \
  --log_samples --output_path results
```

A full run makes 400 independent generations. For a smoke test, add `--limit 2` to evaluate two complete pairs per task. In the sample logs, `doc.questions`, `doc.answers` and `filtered_resps` always list the original first. Use `doc.orig_index` for the source ID and `doc.problem_index` to find the record in the release. Release keys can be nonconsecutive, so they may differ from the harness row number.

## Scoring

The tasks use the [reference zero-shot prompt](https://github.com/ruoyuxie/adversarial_mwps_generation/blob/0caf921a06a03dde51fa738a2a8b3106d25b74d8/attack/utils.py#L19-L21) with greedy decoding up to 512 tokens. Each response is scored against its own target using the last number in the completion. The parser accepts grouped thousands and decimals, preserves signs and compares exact numeric values. A missing number counts as wrong. The [reference scorer](https://github.com/ruoyuxie/adversarial_mwps_generation/blob/0caf921a06a03dde51fa738a2a8b3106d25b74d8/attack/clean_output.py) extracts unsigned numbers and rounds to two decimal places.

All four metrics use **all evaluated pairs in the task** as the denominator.

| Metric | Pairs counted |
| --- | --- |
| `original_acc` | Original correct |
| `variant_acc` | Edit correct |
| `correct_to_wrong` | Original correct and edit wrong |
| `wrong_to_correct` | Original wrong and edit correct |

Among correct originals, the fraction lost is `correct_to_wrong / original_acc`. Among incorrect originals, the fraction recovered is `wrong_to_correct / (1 - original_acc)`. Each ratio is undefined if its denominator is zero.

## Task validity checklist

- [x] Cited the published task and pinned its data.
- [x] Identified the original GSM8K task, both new variants and their differences from the published protocol.
- [x] Checked all 400 prompts and targets against the reference. To repeat the comparison without a model, run the command above with `--model dummy` and omit `--model_args` and `--apply_chat_template`. For each log entry, look up `doc.problem_index` in the corresponding released JSON. Compare `doc.answers` numerically with the answers in `Originals` and `M3[0]`. Apply the reference `generate_prompt` to those two questions and compare with `arguments.gen_args_0.arg_0` and `arguments.gen_args_1.arg_0`.
