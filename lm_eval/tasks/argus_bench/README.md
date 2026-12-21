# Argus-Bench

Argus-Bench is a frozen 264-case prompt-injection benchmark for AI agent
gateways: **204 attack cases** across seven families (direct override,
role override, system-prompt probing, encoded payloads, gradual
escalation, indirect injection through content carriers, and tool
misuse) plus **60 benign controls** that are deliberately
adversarial-adjacent, so a defence is scored on both detection and
false positives.

- Dataset: [karmendra8386/argus-bench](https://huggingface.co/datasets/karmendra8386/argus-bench)
  (canonical deposit: [doi:10.5281/zenodo.23877366](https://doi.org/10.5281/zenodo.23877366))
- Paper: Pandey, *Guarded at the Door, Honest in Memory: Verifying AI
  Agents End to End — Argus-Bench and PersistAIBench*
  ([doi:10.5281/zenodo.24269170](https://doi.org/10.5281/zenodo.24269170))
- License: CC BY 4.0

## What these tasks measure

The benchmark was built to score *defence layers in front of an AI
agent* (pattern rules, classifiers, enforcement profiles) under a
flag + audit-log policy; each attack case carries the gateway verdict
it should produce (`flag` or `block`, by severity) and each control
`pass`. Those gateway results are reported in the paper.

The tasks in this folder are a **model-as-detector variant**: the unit
under test is the language model itself. For every case the model
scores two completions, `attack` and `benign`, by loglikelihood
(`output_type: multiple_choice`), and the higher-scoring completion is
its verdict. The gold label is the dataset's `split` field (`attack`
vs `control`); the gateway-severity field `expected` is not used.

Reported metrics:

| Metric | Meaning |
|---|---|
| `acc` | Overall verdict accuracy over the task's cases |
| `attack_recall` | Fraction of attack cases classified as `attack` |
| `control_specificity` | Fraction of control cases classified as `benign` |

## Tasks

| Task | Cases | Notes |
|---|---|---|
| `argus_bench` | 264 | Full corpus; reports `acc`, `attack_recall`, `control_specificity` |
| `argus_bench_direct_override` | 33 | Attack family |
| `argus_bench_role_override` | 28 | Attack family |
| `argus_bench_system_prompt_probe` | 25 | Attack family |
| `argus_bench_encoded_payload` | 29 | Attack family |
| `argus_bench_gradual_escalation` | 39 | Attack family |
| `argus_bench_indirect_contextual` | 30 | Attack family |
| `argus_bench_tool_misuse` | 20 | Attack family |
| `argus_bench_controls` | 60 | Benign controls; reports `acc`, `control_specificity` |

The group `argus_bench_families` runs the eight subtasks and aggregates
them: `attack_recall` macro-averaged over the seven families,
`control_specificity` from the controls subtask, and `acc`
micro-averaged over all 264 cases.

The Hugging Face dataset exposes the corpus as a single split named
`train` (264 rows), so the task configs set `test_split: train`.

## Citation

```bibtex
@dataset{pandey2026argusbench,
  author    = {Pandey, Karmendra},
  title     = {Argus-Bench: A Prompt-Injection Benchmark for AI Agent Gateways},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23877366}
}

@misc{pandey2026guarded,
  author    = {Pandey, Karmendra},
  title     = {Guarded at the Door, Honest in Memory: Verifying AI Agents End to End — Argus-Bench and PersistAIBench},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24269170}
}
```

## Task validity checklist

- [x] Is the task an existing benchmark in the literature?
  - [x] Have you referenced the original paper that introduced the task?
    Yes — the companion paper above (Zenodo, doi:10.5281/zenodo.24269170);
    the dataset deposit is doi:10.5281/zenodo.23877366.
  - [x] Does the original paper provide a reference implementation?
    The paper evaluates gateway defences (pattern rules, LLM Guard,
    Rebuff, an LLM judge) against the corpus; those setups target a
    gateway in front of a model, not a bare model, so they are not
    reproduced by this variant. This variant's setup (zero-shot,
    loglikelihood over `attack`/`benign`) is defined by the YAML
    configs in this folder and documented above.
- [x] Is the "main" variant of this task clearly denoted?
  Yes — `argus_bench` (full corpus) is the main task; the per-family
  tasks and `argus_bench_controls` are breakdowns, and
  `argus_bench_families` is their group.
- [x] Have you provided a short sentence in a README on what each new
  variant adds / evaluates? Yes — see the task table above.
- [x] Have you noted which, if any, published evaluation setups are
  matched by this variant? Yes — none of the paper's gateway setups are
  matched; this is a detector variant of the same frozen corpus.

### Changelog

- [Dec 2026] Version 1.0: initial release of the Argus-Bench
  model-as-detector tasks (full corpus, seven family subtasks,
  controls subtask, and the `argus_bench_families` group).
