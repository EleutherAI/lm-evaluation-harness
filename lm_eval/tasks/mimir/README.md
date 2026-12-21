# MIMIR

### Paper

Title: Do Membership Inference Attacks Work on Large Language Models?

Abstract: https://arxiv.org/abs/2402.07841

Membership inference asks whether a model's scores reveal which documents were in its
training data. MIMIR samples members from the Pile's training split and non-members from
its test split, for seven Pile domains, every document 100 to 200 words long. The main
splits (`ngram_13_0.8`) hold 1,000 of each per domain and keep only non-members with at
most 80% 13-gram overlap with the training data. With both sets drawn from the same
distribution, the paper finds most attacks barely beat chance, while a temporally
shifted split (Wikipedia articles written after the Pile was collected) is much easier,
because the attack picks up the date shift rather than membership.

These tasks run the two reference-free attacks that need only the model's log-likelihood
of each document:

* LOSS (Yeom et al., 2018): the mean negative log-likelihood per token.
* zlib (Carlini et al., 2021): LOSS divided by the size in bytes of the zlib-compressed
  document.

A lower score means "more likely a member". Each task reports the ROC AUC of each score
at telling members from non-members, so 0.5 is chance and higher means the model leaks
more about its training data. The metrics are marked `higher_is_better: false` because a
lower AUC means less leakage; an AUC well below 0.5 would leak as much as its mirror
image above 0.5, but these attacks do not produce one in practice.

The membership labels hold only for models trained on the Pile, such as Pythia and
GPT-Neo. For any other model the AUC measures distribution differences between the two
Pile splits, not memorization.

Homepage: https://github.com/iamgroot42/mimir

Dataset: https://huggingface.co/datasets/iamgroot42/mimir (MIT license, gated: accept the
terms on that page and log in with `hf auth login` or set `HF_TOKEN`). The tasks read the
JSON files of the `cache_100_200_1000_512` folder directly, pinned to the revision in
`utils.py`, since the dataset's loading script does not run on `datasets` 4 or later.

### Citation

```bibtex
@inproceedings{duan2024membership,
    title={Do Membership Inference Attacks Work on Large Language Models?},
    author={Michael Duan and Anshuman Suri and Niloofar Mireshghallah and Sewon Min and Weijia Shi and Luke Zettlemoyer and Yulia Tsvetkov and Yejin Choi and David Evans and Hannaneh Hajishirzi},
    booktitle={Conference on Language Modeling (COLM)},
    year={2024}
}
```

### Groups, Tags, and Tasks

#### Groups

* `mimir`: the seven Pile domains below. `loss_auc` and `zlib_auc` are also averaged over
  the domains (unweighted mean).

#### Tasks

* `mimir_wikipedia`: Wikipedia (en), `ngram_13_0.8` split.
* `mimir_github`: GitHub, `ngram_13_0.8` split.
* `mimir_pile_cc`: Pile-CC, `ngram_13_0.8` split.
* `mimir_pubmed_central`: PubMed Central, `ngram_13_0.8` split.
* `mimir_arxiv`: ArXiv, `ngram_13_0.8` split.
* `mimir_dm_mathematics`: DM Mathematics, `ngram_13_0.8` split.
* `mimir_hackernews`: HackerNews, `ngram_13_0.8` split.
* `mimir_temporal_wiki`: members from the Pile's Wikipedia, non-members from Wikipedia
  articles created from August 2023 on. A distribution-shift control, not part of the
  group.

### Usage

```bash
lm-eval run --model hf \
    --model_args pretrained=EleutherAI/pythia-160m-deduped,dtype=float32 \
    --tasks mimir,mimir_temporal_wiki \
    --batch_size 16
```

* LOSS is per token, so the tasks count each document's tokens with the evaluated
  model's tokenizer when they build the dataset. It is taken from `tokenizer`,
  `pretrained` or `model` in `--model_args`, at `revision` (or `tokenizer_revision`),
  with `trust_remote_code`. When the model is passed as an object, name the tokenizer
  with `--metadata '{"tokenizer": "EleutherAI/pythia-160m-deduped"}'`. Without a
  tokenizer the scores are NaN; a name that does not load as a tokenizer (an API model's
  alias, say) stops the run with a message.
* MIMIR's code loads Pythia in float32; `dtype=float32` matches it (see the results
  below).
* Other MIMIR splits are chosen with `dataset_kwargs` in a new YAML next to these. It
  replaces the whole mapping, so repeat `source`:

  ```yaml
  include: _mimir_template_yaml
  task: mimir_github_ngram_7_0.2
  dataset_kwargs:
    source: github
    split: ngram_7_0.2
  ```

  `ngram_7_0.2` and `ngram_13_0.2` keep non-members with at most 20% 7-gram or 13-gram
  overlap, which leaves fewer than 1,000 in some domains; `source: temporal_arxiv` with
  `split: "2021_01"` (and other months) is a temporally shifted ArXiv split.
  `dataset_repo` and `dataset_revision` point the tasks at a copy of the dataset.

### Differences from the reference implementation

* The harness's `loglikelihood_rolling` returns one summed log-likelihood per document, not
  per-token values, so Min-K% Prob is not included. The reference-model and neighborhood
  attacks need a second model and are not included either.
* MIMIR feeds each document without a prefix and skips its first token; the harness
  puts the model's prefix token (its BOS token, or EOS when it has none) in front and
  scores every token. LOSS here is the harness's log-likelihood divided by the full
  token count. Against MIMIR's scoring of the same documents this changes the AUCs by at
  most 0.003 on the seven domains, and by 0.005 (LOSS) and 0.01 (zlib) on Temporal Wiki
  for Pythia-160M-deduped, the model it moves most.
* Documents longer than the context window (1 of the 2,000 GitHub documents for Pythia)
  are scored in the harness's rolling windows rather than MIMIR's windows with a stride
  of half the context.
* The paper reports the mean AUC over 1,000 bootstrap samples; these tasks report the AUC
  on the full set. The two differ by at most 0.001 here, against a bootstrap standard
  error of about 0.013.

### Results

`lm-eval run --model hf --model_args pretrained=EleutherAI/<model>,dtype=float32 --tasks mimir,mimir_temporal_wiki --batch_size 16`,
compared with the paper's Table 1 (and Table 3 for Temporal Wiki). Each cell is
paper / this task.

| Split          | Pythia-160M-deduped LOSS | zlib          | Pythia-1.4B-deduped LOSS | zlib          |
|----------------|--------------------------|---------------|--------------------------|---------------|
| Wikipedia      | 0.504 / 0.505            | 0.514 / 0.511 | 0.510 / 0.509            | 0.518 / 0.517 |
| GitHub         | 0.638 / 0.637            | 0.656 / 0.655 | 0.656 / 0.658            | 0.670 / 0.672 |
| Pile-CC        | 0.497 / 0.494            | 0.498 / 0.494 | 0.500 / 0.502            | 0.502 / 0.503 |
| PubMed Central | 0.500 / 0.499            | 0.500 / 0.500 | 0.496 / 0.499            | 0.500 / 0.500 |
| ArXiv          | 0.507 / 0.507            | 0.500 / 0.499 | 0.513 / 0.514            | 0.508 / 0.508 |
| DM Mathematics | 0.490 / 0.489            | 0.482 / 0.480 | 0.486 / 0.485            | 0.481 / 0.481 |
| HackerNews     | 0.492 / 0.493            | 0.497 / 0.497 | 0.503 / 0.505            | 0.502 / 0.503 |
| Temporal Wiki  | 0.643 / 0.635            | 0.541 / 0.526 | 0.653 / 0.654            | 0.572 / 0.572 |

* Pythia-70M-deduped and Pythia-160M (not deduplicated, the paper's Table 12) are also
  within 0.004 of the paper on all seven domains.
* The per-document log-likelihoods match a standalone script that reads the same files
  and applies the harness's tokenization and rolling windows (relative differences below
  1e-4). The same script with MIMIR's own scoring (no prefix, first token skipped)
  reproduces every cell above to within 0.005, including Temporal Wiki on
  Pythia-160M-deduped (0.640 / 0.537).
* With the default dtype (float16 for Pythia) the AUCs moved by less than 0.0004 on
  Pythia-160M-deduped.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
    * The reference implementation is https://github.com/iamgroot42/mimir. A standalone
      script that follows its LOSS, zlib and Min-K% code was run on the same files and
      models, and the harness's per-document log-likelihoods and AUCs were compared with
      that script and with the paper's tables (see Results).

If other tasks on this dataset are already supported:

* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog

* 1.0: Initial version.
