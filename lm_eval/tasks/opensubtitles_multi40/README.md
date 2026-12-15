# OpenSubtitles Multi40

## Paper

Title: `OpenSubtitles2024: A Massively Parallel Dataset of Movie Subtitles for MT Development and Evaluation` (LREC 2026)

Sentence-level translation of movie and TV subtitles between 40 languages. The test set holds about 6000 subtitle segments from 15 movies / episodes, aligned across all 40 languages, so every one of the 1560 translation directions is evaluated on the same content. Scores are BLEU and chrF.

Homepage: https://huggingface.co/datasets/Helsinki-NLP/OpenSubtitles2024-40-langs-15-movies (gated: accept the terms on the dataset page, then run `hf auth login` or set `HF_TOKEN`). License: `odc-by`.

### Citation

```text
@inproceedings{tiedemann-luo-2026-opensubtitles2024,
  title={OpenSubtitles2024: A Massively Parallel Dataset of Movie Subtitles for MT Development and Evaluation},
  author={Tiedemann, Jörg and Luo, Hengyu},
  booktitle={Proceedings of the 15th edition of the Language Resources and Evaluation Conference (LREC 2026)},
  year={2026}
}
```

### Groups, Tags, and Tasks

Language codes: `ar bg cs da de el en es et fa fi fr he hi hr hu id it ko lt lv ms nl no pl pt pt_BR ro ru sk sl sr sv ta te tr uk vi zh_CN zh_TW`. Task and group names use them in lower case (`pt_br`, `zh_cn`, `zh_tw`).

#### Groups

* `opensubtitles_multi40_en_xx`, `opensubtitles_multi40_xx_en`: English into all other languages, and all other languages into English. The main benchmark.
* `opensubtitles_multi40_<src>_xx`: one source language into all 39 others.
* `opensubtitles_multi40_xx_<tgt>`: all 39 other languages into one target language.
* `opensubtitles_multi40_all_pairs`: all 1560 directions. Expensive; prefer the groups above or split into several jobs.

#### Tags

* `opensubtitles_multi40`: all directed tasks.
* `opensubtitles_src_<lang>`, `opensubtitles_tgt_<lang>`, `opensubtitles_<src>_to_xx`: directed tasks filtered by source or target language.

#### Tasks

* `opensubtitles_multi40_<src>_to_<tgt>`: translate the `<src>` subtitles into `<tgt>`, e.g. `opensubtitles_multi40_en_to_fi`.
* `opensubtitles_multi40_pair`: one task whose direction is set at run time with `--metadata '{"src_lang": "fi", "tgt_lang": "sv"}'`. `--metadata` applies to every task in the command, so run this task on its own.

## Usage

```bash
lm_eval run \
  --model hf \
  --model_args pretrained=YOUR_MODEL,enable_thinking=False \
  --apply_chat_template \
  --tasks opensubtitles_multi40_en_xx
```

* **Chat (instruct) models need `--apply_chat_template`.** Without it, they treat the prompt as text to continue and may copy the source sentence instead of translating it. Check the model card if you are unsure: for example, `Qwen3.5-0.8B` is a chat model and `Qwen3.5-0.8B-Base` is the base model.
* **Base models:** remove `--apply_chat_template` and `enable_thinking=False`.
* **Reasoning models:** the command above turns thinking off, which is the recommended setting. `enable_thinking` only has an effect if the model's chat template supports it. To evaluate with thinking on, see below.
* **vLLM:** replace `--model hf` with `--model vllm` and add `--batch_size auto`; the other arguments stay the same. In our tests with vLLM 0.19.1, the scores were nearly the same as with `--model hf`.
* If you use a released `lm-evaluation-harness` that does not include this task yet, copy this folder anywhere and add `--include_path /path/to/opensubtitles_multi40`.

### Evaluating with thinking on

Thinking does not work with the default settings, because 256 new tokens are too few for the reasoning and the translation. Raise the limit and tell the harness where the reasoning ends:

```bash
lm_eval run \
  --model hf \
  --model_args "pretrained=YOUR_MODEL,enable_thinking=True,think_end_token=</think>" \
  --apply_chat_template \
  --gen_kwargs max_gen_toks=4096 \
  --log_samples --output_path results \
  --tasks opensubtitles_multi40_en_xx
```

The reasoning is removed and only the translation after `</think>` is scored. If the model reaches the token limit before `</think>`, there is no translation to score and the segment counts as a bad one. Look for this in the logged samples before reporting results. In our tests, Qwen3.5-0.8B and Qwen3.5-2B failed to finish most segments within 4096 tokens.

## Evaluation protocol

* **Zero-shot only.** The dataset has only a `devtest` split, so there is no separate pool of few-shot examples. The config sets `num_fewshot: 0`, and the harness ignores `--num_fewshot` for these tasks.
* **Prompt** (`utils.doc_to_text`):
  ```
  Translate the following sentence from {source language name} to {target language name}:
  {source sentence}
  Translation:
  ```
* **Output processing.** Generation stops at an end-of-sequence token or `max_gen_toks` (256), not at newlines. The `extract_translation` filter removes any reasoning block and keeps the first non-empty line of the answer.
* **Metrics.** Corpus BLEU and chrF (sacrebleu), with one reference per segment. BLEU uses the `zh` tokenizer for Chinese targets and `13a` otherwise.
* **`--limit N` takes the first N segments, not a random sample.** Segments are ordered by movie, so a small N covers only a few of the 15 movies. Use the full test set for reported numbers.

## Customizing the prompt

To change the prompt, create your own tasks in a separate directory. Do not edit the files in this folder. Scores from a different prompt are not comparable to the official tasks, so report the prompt you used.

A prompt is a Jinja template. `{{src}}` is the source sentence, and `{{src_lang_name}}` / `{{tgt_lang_name}}` are the language names, e.g. `English`. The language codes are available as `{{src_lang}}` / `{{tgt_lang}}`. For example, `{{src_lang_name}}: {{src}}\n{{tgt_lang_name}}:` becomes:

```
English: Are we nearly there?
German:
```

Only the first non-empty line of the answer is scored, so the prompt must not ask for anything before the translation.

### One direction

Save this as `my_task/my_opensubs_en_to_de.yaml`, with the real path to this folder in `include`:

```yaml
include: /path/to/opensubtitles_multi40/_opensubtitles_multi40_common.yaml
task: my_opensubs_en_to_de
doc_to_text: "{{src_lang_name}}: {{src}}\n{{tgt_lang_name}}:"
metadata:
  version: 2
  dataset_dir: Helsinki-NLP/OpenSubtitles2024-40-langs-15-movies
  split: devtest
  src_lang: en
  tgt_lang: de
```

Then, in the [Usage](#usage) command, replace the `--tasks` line with:

```bash
--include_path my_task --tasks my_opensubs_en_to_de
```

### Many directions

`_generate_configs.py` writes these YAML files for you. From the repository root, this creates tasks from English into the 39 other languages:

```bash
python lm_eval/tasks/opensubtitles_multi40/_generate_configs.py \
  --src_langs en \
  --prefix my_opensubs \
  --output_dir my_opensubs_tasks \
  --doc_to_text '{{src_lang_name}}: {{src}}\n{{tgt_lang_name}}:'
```

* `--src_langs`: source languages, comma-separated. Use `--all_sources` instead for all 1560 directions.
* `--prefix`: start of the new task names, e.g. `my_opensubs_en_to_de`.
* `--output_dir`: where to write the new YAML files.
* `--doc_to_text`: your prompt.

Then, in the [Usage](#usage) command, replace the `--tasks` line with the following. `my_opensubs_en_xx` runs all generated tasks with English as the source:

```bash
--include_path my_opensubs_tasks --tasks my_opensubs_en_xx
```

### System prompt

To keep the default prompt and only add a system message, use an official task with `--apply_chat_template --system_instruction "..."`. No new files are needed.

## Files

* `_opensubtitles_multi40_common.yaml`: shared config (generation, filter, metrics).
* `utils.py`: dataset loader, prompt, output filter, and BLEU aggregation.
* `pair.yaml`: the run-time configurable `opensubtitles_multi40_pair` task.
* `pairs/`, `groups/`: generated by `_generate_configs.py`. To regenerate the official configs, run from the repository root:
  ```bash
  python lm_eval/tasks/opensubtitles_multi40/_generate_configs.py --all_sources --write_all_pairs_group \
    --languages ar,bg,cs,da,de,el,en,es,et,fa,fi,fr,he,hi,hr,hu,id,it,ko,lt,lv,ms,nl,no,pl,pt,pt_BR,ro,ru,sk,sl,sr,sv,ta,te,tr,uk,vi,zh_CN,zh_TW
  ```

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [ ] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

If other tasks on this dataset are already supported:

* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog

* \[Dec 15, 2026\] (PR #3706) Version 1 -> 2:
  * BLEU into `zh_CN` / `zh_TW` now uses the `zh` tokenizer. Version 1 BLEU for these targets is not meaningful.
  * Generation no longer stops at the first newline, which had made it impossible to get a translation with thinking on. The new `extract_translation` filter removes the reasoning and keeps the first line of the answer. Thinking still needs a higher `max_gen_toks`.
  * `num_fewshot` is fixed to 0.
  * `max_gen_toks` raised from 128 to 256.
  * Custom prompts: new `src_lang_name` / `tgt_lang_name` fields and generator options `--doc_to_text` / `--output_dir`.
