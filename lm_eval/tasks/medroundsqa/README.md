# MedRoundsQA

## Paper

Title: `MedRoundsQA: A Persona and Difficulty Aware Evaluation for Multi-Turn Medical Consultations`

Abstract: https://arxiv.org/abs/2609.12851

MedRoundsQA contains 1,387 board-exam cases from MedQA, MedMCQA and NEJM across 17 specialties. Each case is a structured 24-slot clinical record (symptoms, history, habits, examination findings) with a free-text reference diagnosis. The paper evaluates diagnosis in a single turn from the full record, and in multi-turn consultations with a simulated patient. These tasks cover the single-turn setting: the model reads the record with the reference diagnosis removed and names the single most likely diagnosis.

Homepage: https://github.com/youssefkhalil320/MedRoundsQA

Dataset: https://huggingface.co/datasets/youssefkhalil320/MedRoundsQA (pinned to revision `2b9b65e`)

### Citation

```text
@article{mohamed2026medroundsqa,
  title={MedRoundsQA: A Persona and Difficulty Aware Evaluation for Multi-Turn Medical Consultations},
  author={Mohamed, Youssef and Heakl, Ahmed and Cui, Qinrong and Liang, Junhong and Ali, Rafiq and Babillie, Bdour and Dunbayeva, Nazira and Gao, Lang and Hussein, Omar and Nada, Ahmed and Mohamed, Ahmed Mohamed Magdy and Liu, Jinghui and Khan, Salman and Razzak, Imran and Wang, Yuxia and Chen, Xiuying},
  journal={arXiv preprint arXiv:2609.12851},
  year={2026}
}
```

### Groups, Tags, and Tasks

#### Groups

* Not part of a group yet.

#### Tags

* None.

#### Tasks

* `medroundsqa_llm_judged`: single-turn diagnosis scored by an LLM judge with the paper's prompt. This is the paper's Dx(ST) metric (`acc`) and the variant to report. Needs `OPENAI_API_KEY`.
* `medroundsqa`: the same generations scored without a judge, by `exact_match` and token `f1` against the reference diagnosis. Runs offline, but is not comparable to the paper.

### Usage

```bash
# Paper metric (GPT-4o judge, as in the paper)
export OPENAI_API_KEY=...
lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-8B --apply_chat_template --tasks medroundsqa_llm_judged

# Judge-free string match
lm_eval --model hf --model_args pretrained=Qwen/Qwen3-8B --apply_chat_template --tasks medroundsqa
```

The judge defaults to `gpt-4o-2024-08-06`. Set `MEDROUNDSQA_JUDGE_MODEL` to use another model, and `OPENAI_BASE_URL` to use any OpenAI-compatible server.

### Scoring note

The paper scores with an LLM judge because diagnoses have many surface forms (synonyms, abbreviations, different specificity). `medroundsqa_llm_judged` reuses the judge prompt of the reference `evaluate_diagnoses.py` (greedy, 8 tokens, `correct` or `incorrect`). An empty answer or a judge reply without a verdict counts as incorrect, as in the reference.

`medroundsqa` normalizes the first non-empty line of the answer (lowercase, no punctuation or articles, no leading `Diagnosis:`) and compares it with the reference. A reference ending in a parenthetical alias, such as `hepatocellular carcinoma (HCC)`, also accepts each half. Its scores are much lower than the judged accuracy and should not be compared with the paper.

### Differences from the paper

* The prompt is the reference `run_single_turn.py` prompt, verbatim. The record is serialized exactly as in the reference, from the released JSON file.
* Decoding is greedy with up to 2048 new tokens. The paper samples with temperature 0.5 and top_p 0.9.
* The multi-turn consultation setting (Dx(MT)) needs a second model as the simulated patient and is not included here.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [x] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?
    The prompt and judge are copied from the reference implementation, and all 1,387 rendered prompts were checked to match `run_single_turn.py` exactly.

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [x] Have you noted which, if any, published evaluation setups are matched by this variant?

### Changelog

* 1.0: Initial release.
