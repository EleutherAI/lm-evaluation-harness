# RareBench

## Paper

Title: `RareBench: Can LLMs Serve as Rare Diseases Specialists?`

Abstract: https://arxiv.org/abs/2402.06341

RareBench (KDD 2024) evaluates language models on rare diseases. These tasks cover its differential diagnosis setting (Task 4 in the paper): the model reads a patient's phenotypes, such as "Macrocephaly, Dystonia, Cerebral atrophy", and lists the 10 most likely diagnoses. The score is how often the confirmed disease is among the first 1, 3 or 10.

Homepage: https://github.com/chenxz1111/RareBench

Dataset: https://huggingface.co/datasets/chenxz/RareBench (Apache-2.0, pinned to revision `6f054e0`)

### Citation

```text
@inproceedings{chen2024rarebench,
  title={RareBench: Can LLMs Serve as Rare Diseases Specialists?},
  author={Chen, Xuanzhong and Mao, Xiaohao and Guo, Qihan and Wang, Lun and Zhang, Shuyang and Chen, Ting},
  booktitle={Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  pages={4850--4861},
  year={2024}
}
```

### Groups, Tags, and Tasks

#### Groups

* `rarebench`: all public cases, scored offline by matching disease names. This is the main variant. It is free and repeatable, but usually scores lower than a judge, so use it to compare models rather than as an absolute score.
* `rarebench_llm_judged`: the same cases, scored by an LLM judge as in the reference implementation. Needs the `openai` package, `OPENAI_API_KEY` and `RAREBENCH_JUDGE_MODEL`.

Group scores weight every case equally. Phenylketonuria alone is 148 of the 624 RAMEDIS cases, so read the four sources separately too.

#### Tasks

Each task also has an `_llm_judged` version.

| Task                | Cases | Source                                          |
|---------------------|------:|-------------------------------------------------|
| `rarebench_ramedis` |   624 | RAMEDIS, rare metabolic diseases                |
| `rarebench_lirical` |   370 | Published case reports collected for LIRICAL    |
| `rarebench_hms`     |    87 | A retrospective study of diagnosis support      |
| `rarebench_mme`     |    40 | Matchmaker Exchange                             |

### Usage

```bash
lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct --apply_chat_template --tasks rarebench
```

For the judged variant, set `RAREBENCH_JUDGE_MODEL` to the judge, and `OPENAI_BASE_URL` to use any OpenAI-compatible server. There is no default, because OpenAI has shut down the reference's judge, `gpt-3.5-turbo-1106`. Scores from different judges are not directly comparable. The judge runs after all answers are generated, so try `--limit 1` first. A reply without a rank counts as a miss and is logged.

For models that write their reasoning in the answer, set `think_end_token` in `--model_args` (`hf`, `vllm`), or the reasoning is scored as the list.

### Scoring

`rarebench` reads the first 10 numbered lines of the answer and looks for a name of the confirmed disease, using the names that ship with the dataset. Case, punctuation, accents, British spelling and OMIM's inverted titles are ignored, as are Roman or Arabic subtype numbers and text in brackets inside a name. A missing subtype, such as a number or "type B", is accepted ("Parkinson disease" for "Parkinson disease 7"), unless a single word would be left ("Tyrosinemia" for "Tyrosinemia type I"). A different one after the name is not accepted, but one given only in an abbreviation, "Glutaric acidemia (GA-II)", is overlooked. A disease named only in an explanation does not count. Of a diagnosis longer than 20 words, only the name before the first comma or semicolon counts. A list written on a single line is split at its numbers, semicolons or commas. Less common layouts are not read reliably: tables, JSON, several numbered lists in one answer, a dash (`—`) before each name, and unnumbered lists with explanations on their own lines.

The authors published 2,250 answers from six models, for 75 cases, with the judge's verdicts. On those, the name matching agrees with the judge on 94.9% of answers for top-10 recall and 97.9% for top-1, and recall@10 comes out up to 6 points lower, depending on the model. The matching rules were adjusted on those same answers, which cover only 16 diseases.

On answers the rules were not adjusted on, the gap is much wider. For 160 other diseases, with one answer each from two Claude models and a third as the judge, agreement was 75.0% for top-10 recall and 88.8% for top-1. Name matching gave a recall@10 of 0.444 and the judge 0.631. Most of the misses are synonyms or gene names that the dataset does not list, such as "FOXG1 syndrome" for the congenital variant of Rett syndrome. That judge was not checked by a clinician, and it marked 21 of the 160 as borderline.

Broad names in the dataset also accept related diseases: "Methylmalonic acidemia" accepts "Methylmalonic acidemia with homocystinuria".

### Results

Greedy decoding, zero-shot, `--apply_chat_template`:

| Model                      | Task                | recall@1 | recall@3 | recall@10 |
|----------------------------|---------------------|---------:|---------:|----------:|
| Qwen/Qwen2.5-0.5B-Instruct | `rarebench`         |    0.025 |    0.048 |     0.055 |
|                            | `rarebench_ramedis` |    0.032 |    0.069 |     0.077 |
|                            | `rarebench_lirical` |    0.016 |    0.022 |     0.030 |
|                            | `rarebench_hms`     |    0.023 |    0.034 |     0.034 |
|                            | `rarebench_mme`     |    0.000 |    0.000 |     0.000 |

In 60 of the 1,121 cases (51 in RAMEDIS), one of the listed symptoms is itself a name of the disease, such as "Methylmalonic aciduria". Repeating the symptoms can score there.

### Differences from the paper

* The paper's headline results cover 2,185 cases, about half of them from a private hospital dataset. Only the 1,122 public cases are used here, so scores are not comparable with those results.
* One HMS case is dropped because the dataset has no name for its disease.
* `PUMCH_ADM` (75 cases) is listed on the dataset page but is not in the download.
* Decoding is greedy with up to 1,000 new tokens.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
    All 1,121 prompts and reference answers were checked to be identical to those built by the reference `prompt.py` and `mydataset.py`.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog

* 1.0: Initial release.
