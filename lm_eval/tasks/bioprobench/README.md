# BioProBench

### Paper

Title: `BioProBench: A Corpus and Benchmark for Biological Protocol Reasoning in Autonomous Science` (*ICML 2026*)

Abstract: https://arxiv.org/abs/2505.07889

BioProBench is a comprehensive multi-task benchmark designed to evaluate Large Language Models (LLMs) on biological protocol understanding, procedural ordering, error detection, and step-by-step protocol synthesis across 16 life-science subdomains.

Homepage: https://yuyangsunshine.github.io/BioPro-Project/
Official Repository: https://github.com/YuyangSunshine/bioprobench
Hugging Face Dataset: https://huggingface.co/datasets/BioProBench/BioProBench

### Citation

```bibtex
@inproceedings{liu2026bioprobench,
  title={BioProBench: A Corpus and Benchmark for Biological Protocol Reasoning in Autonomous Science},
  author={Liu, Yuyang and Lv, Liuzhenghao and Zhang, Xiancheng and Wang, Jingya and Yuan, Li and Tian, Yonghong},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026}
}
```

### Groups and Tasks

#### Groups

* `bioprobench`: Evaluates the full BioProBench suite (`bioprobench_pqa_mc`, `bioprobench_pqa_gen`, `bioprobench_ord`, `bioprobench_err`, `bioprobench_gen`).

#### Tasks

* `bioprobench_pqa_mc`: Log-likelihood multiple-choice evaluation on Protocol Question Answering (1,200 test items; reports `acc` and `acc_norm`).
* `bioprobench_pqa_gen`: Generative cloze QA with self-reported confidence calibration matching the ICML 2026 prompt (`acc`, `brier_score`, `parse_rate`).
* `bioprobench_ord`: Procedural step ordering on shuffled biological protocols (1,161 test items; reports `exact_match`, `kendall_tau`, `parse_rate`).
* `bioprobench_err`: Protocol step error detection across operation, reagent, and quantitative parameter corruptions (1,200 test items; reports `acc`, `err_f1`, `err_precision`, `err_recall`, `parse_rate`).
* `bioprobench_gen`: Step-by-step biological protocol generation (772 test items; reports `token_f1`, `rougeL`, `bleu2`).

### Usage

Run immediately from a local checkout without modifying `lm-eval` internals:

```bash
lm_eval --model vllm \
  --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct \
  --include_path ./integrations/lm_evaluation_harness \
  --tasks bioprobench \
  --batch_size auto
```

Or after merging into `EleutherAI/lm-evaluation-harness` (`lm_eval/tasks/bioprobench/`):

```bash
lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-7B-Instruct \
  --tasks bioprobench_pqa_mc,bioprobench_ord,bioprobench_err \
  --batch_size 8
```

### Checklist

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
