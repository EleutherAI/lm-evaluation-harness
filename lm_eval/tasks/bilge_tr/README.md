# BILGE-TR Benchmarks

Turkish evaluation suite released by TÜBİTAK BİLGEM ([`BILGEM-AI`](https://huggingface.co/BILGEM-AI)) alongside the Bilge model family.

## Tasks and Groups

### Tag
- `bilge_tr`: Runs the four core tasks (`bilge_arc_challenge_tr`, `bilge_hellaswag_tr`, `bilge_piqa_tr`, `bilge_gsm8k_tr`).

### Tasks
- `bilge_arc_challenge_tr` ([`BILGEM-AI/ARC-Challenge-TR`](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR), `test`, 1,172 items): Cloze multiple-choice science QA (`acc`, `acc_norm`). Dynamically maps both letter (`A–E`) and numeric (`1–4`) option labels.
- `bilge_arc_challenge_tr_mc` (`BILGEM-AI/ARC-Challenge-TR`, `test`, 1,172 items): Label-scoring multiple-choice variant presenting all Turkish options in the prompt and scoring option labels (`acc`, `acc_norm`).
- `bilge_hellaswag_tr` ([`BILGEM-AI/Hellaswag-TR`](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR), `validation`, 1,554 items): 4-way Turkish passage continuation constructed from Turkish how-to and Q&A texts (`acc`, `acc_norm`). Preserves the supplied `[başlık]`/`[bölüm]`/`[adım]` markers.
- `bilge_piqa_tr` ([`BILGEM-AI/PIQA-TR`](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR), `validation`, 1,838 items; `train`, 150 items): 2-way Turkish physical commonsense reasoning (`acc`, `acc_norm`).
- `bilge_gsm8k_tr` ([`BILGEM-AI/GSM8K-TR`](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR), `test`, 1,319 items; `train`, 7,473 items): 5-shot generative Turkish math word problems (`exact_match`, `strict-match` and `flexible-extract`).

> Note: When evaluating models whose `generation_config.json` sets `repetition_penalty != 1.0` (e.g., `BILGEM-AI/Bilge-9B-base` defaults to `1.1`), pass `--gen_kwargs repetition_penalty=1.0` for `bilge_gsm8k_tr`.

## Reference Results (`NVIDIA L4`, BF16)

Evaluated with `dtype=bfloat16`, `transformers 5.27.1`, and `lm_eval 0.4.13`:

| Task (`n`) | Few-shot | `Bilge-9B-base` (`acc` / `acc_norm`) | `glm-4-9b-hf` (`acc` / `acc_norm`) | `Qwen3-8B-Base` (`acc` / `acc_norm`) |
|---|---:|---:|---:|---:|
| `bilge_arc_challenge_tr` (1,172) | 0 | 44.62% / 46.76% | 41.13% / 44.45% | 42.58% / 44.20% |
| `bilge_arc_challenge_tr_mc` (1,172) | 0 | 68.86% | 79.52% | 83.53% |
| `bilge_hellaswag_tr` (1,554) | 0 | 59.33% / 66.15% | 57.59% / 63.96% | 51.22% / 59.20% |
| `bilge_piqa_tr` (1,838) | 0 | 71.71% / 72.36% | 66.05% / 66.05% | 62.89% / 62.84% |
| `bilge_gsm8k_tr` (1,319, `rp=1.0`, `strict`/`flex`) | 5 | 57.77% / 58.00% | — | — |

## Citations

- **ARC:** Clark et al. (2018), *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge* ([arXiv:1803.05457](https://arxiv.org/abs/1803.05457))
- **HellaSwag:** Zellers et al. (2019), *HellaSwag: Can a Machine Really Finish Your Sentence?* ([ACL P19-1472](https://aclanthology.org/P19-1472/))
- **PIQA:** Bisk et al. (2020), *PIQA: Reasoning about Physical Commonsense in Natural Language* (AAAI 2020)
- **GSM8K:** Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems* ([arXiv:2110.14168](https://arxiv.org/abs/2110.14168))
- **Turkish datasets:** TÜBİTAK BİLGEM (`BILGEM-AI`), https://huggingface.co/BILGEM-AI

## Checklist

- [x] Is the task an existing benchmark in the literature?
  - [x] Have you referenced the original papers and dataset sources?
  - [x] Are all dataset splits publicly accessible on Hugging Face without gating?
- [x] Main variants and `bilge_arc_challenge_tr_mc` clearly documented in README.
