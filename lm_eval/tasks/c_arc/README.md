# C-ARC

### Paper

Title: Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge

Abstract: https://arxiv.org/abs/1803.05457

C-ARC (Continuation ARC) is the ARC-Easy and ARC-Challenge test sets rewritten for continuation-style scoring of base language models. Each question becomes a declarative context that stops where the answer begins, and each choice is only the answer text, lowercase with no final period. Every setup sentence from the original question is kept, and each row was checked by hand. The questions, answer keys, and choice order are unchanged from ARC.

```
Original:   Question: Which characteristic describes the texture of a kitten's fur?\nAnswer: soft
C-ARC:      The texture of a kitten's fur can be described as soft
```

The standard `arc_easy` and `arc_challenge` tasks score each answer after a `Question: ... Answer:` prompt. Small base models often handle that format poorly, so their scores reflect the prompt format as well as their knowledge. C-ARC scores the answer as a natural continuation of a sentence instead.

The data is loaded from [`AxiomicLabs/C-ARC`](https://huggingface.co/datasets/AxiomicLabs/C-ARC), which has the fields `id` (the original ARC id), `context`, `continuations` (`text`, `label`, in the original ARC order and labels) and `answerKey`.

Scores are not directly comparable with `arc_easy` / `arc_challenge`: the questions and answer keys are the same, but the prompt and the choice text are different.

Homepage: https://huggingface.co/datasets/AxiomicLabs/C-ARC

### Citation

```
@article{Clark2018ThinkYH,
  title={Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge},
  author={Peter Clark and Isaac Cowhey and Oren Etzioni and Tushar Khot and Ashish Sabharwal and Carissa Schoenick and Oyvind Tafjord},
  journal={ArXiv},
  year={2018},
  volume={abs/1803.05457}
}
@misc{axiomiclabs2026carc,
  title={C-ARC: Continuation ARC},
  author={AxiomicLabs},
  year={2026},
  howpublished={\url{https://huggingface.co/datasets/AxiomicLabs/C-ARC}}
}
```

### Groups, Tags, and Tasks

#### Groups

None.

#### Tags

* `c_arc`: Evaluates `carc_e` and `carc_c`

#### Tasks

* `carc_e`: ARC-Easy test set (2,376 questions) in continuation style
* `carc_c`: ARC-Challenge test set (1,172 questions) in continuation style

### Checklist

For adding novel benchmarks/datasets to the library:
* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [ ] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

C-ARC is a rewrite of ARC, so there is no reference implementation for this format. Scores were checked against an independent scorer that uses the same tokenization and length normalization.

If other tasks on this dataset are already supported:
* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant?

The scoring setup matches `arc_easy` and `arc_challenge` (zero-shot log-likelihood, `acc` and `acc_norm`). Only the prompt and the choice text differ.

### Changelog
