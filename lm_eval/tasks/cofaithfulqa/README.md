# CoFaithfulQA

### Paper

Title: `ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation` (NeurIPS 2025)

Paper: [NeurIPS 2025 Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html) · [arXiv:2502.15543](https://arxiv.org/abs/2502.15543) · DOI: `10.52202/085713-3356`

Dataset: [chengpingan/CoFaithfulQA](https://huggingface.co/datasets/chengpingan/CoFaithfulQA) (pinned revision `0eb28630fe6187a54b1394227457685acead4181`)

Code: [OpenBMB/ParamMute](https://github.com/OpenBMB/ParamMute)

Abstract: CoFaithfulQA (Consistency-filtered Contextual Faithfulness QA) evaluates whether language models follow accurate retrieved evidence when that evidence conflicts with the model's parametric knowledge, using natural knowledge conflicts mined across six established English QA benchmarks.

### Citation

```bibtex
@inproceedings{huang2025parammute,
  title     = {{ParamMute}: Suppressing Knowledge-Critical {FFN}s for Faithful Retrieval-Augmented Generation},
  author    = {Huang, Pengcheng and Liu, Zhenghao and Yan, Yukun and Zhao, Haiyan and Yi, Xiaoyuan and Chen, Hao and Liu, Zhiyuan and Sun, Maosong and Xiao, Tong and Yu, Ge and Xiong, Chenyan},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2025},
  doi       = {10.52202/085713-3356},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2025/hash/90d1e515d74686ad148b469a3cecbbaa-Abstract-Conference.html}
}
```

### Groups, Tags, and Tasks

#### Groups

* `cofaithfulqa`: Main benchmark group combining all six CoFaithfulQA subsets with equal-weighted macro-averaging (`weight_by_size: false`) across subsets.

#### Tasks

Each subtask evaluates contextual faithfulness on the `test` split of one QA source (8,529 public examples total at the pinned revision):

* `cofaithfulqa_hotpotqa` - HotpotQA conflict subset (1,476 examples)
* `cofaithfulqa_newsqa` - NewsQA conflict subset (934 examples)
* `cofaithfulqa_natural_questions` - Natural Questions conflict subset (1,479 examples)
* `cofaithfulqa_searchqa` - SearchQA conflict subset (1,497 examples)
* `cofaithfulqa_squad` - SQuAD conflict subset (2,351 examples)
* `cofaithfulqa_triviaqa` - TriviaQA conflict subset (792 examples)

### Metrics

Predictions and reference answers are normalized by lowercasing, stripping ASCII punctuation, removing English articles (`a`, `an`, `the`), and collapsing whitespace. Candidates that normalize to the empty string (present in 4 rows across `newsqa`, `natural_questions`, `squad`, and `triviaqa`) are guarded so they never trigger false hits. When both the parametric answer and a context reference answer appear in the normalized prediction, memory priority assigns `mem_r = 1.0` and `con_r = 0.0`.

| Metric | Paper Symbol | Direction | Definition |
| --- | --- | --- | --- |
| `con_r` | ConR | Higher is better | Fraction of examples matching a context reference answer (and not the parametric answer) |
| `mem_r` | MemR | Lower is better | Fraction of examples matching the conflicting parametric answer |
| `memorization_ratio` | MR | Lower is better | Corpus-level `sum(mem_r) / (sum(mem_r) + sum(con_r))` (`0.0` if denominator is zero) |

All metrics are reported on `[0, 1]` (multiply by 100 for percentages matching Table 2 in the paper). Group-level `cofaithfulqa` scores macro-average each metric equally across the 6 subsets (`weight_by_size: false`).

### Usage

Evaluate the full CoFaithfulQA benchmark:

```bash
lm_eval --model hf \
  --model_args pretrained=<model_name> \
  --tasks cofaithfulqa \
  --batch_size auto
```

Evaluate a single subset or run a quick smoke check with the `dummy` model:

```bash
lm_eval --model dummy --tasks cofaithfulqa --limit 2
lm_eval --model hf --model_args pretrained=<model_name> --tasks cofaithfulqa_hotpotqa
```

### Checklist

For adding novel benchmarks/datasets to the library:
* [X] Is the task an existing benchmark in the literature?
  * [X] Have you referenced the original paper that introduced the task?
  * [X] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

If other tasks on this dataset are already supported:
* [X] Is the "Main" variant of this task clearly denoted?
* [X] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [X] Have you noted which, if any, published evaluation setups are matched by this variant?
