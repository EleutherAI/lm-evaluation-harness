# StoryCloze

### Paper

Title: `A Corpus and Evaluation Framework for Deeper Understanding of Commonsense Stories`
Abstract: `https://arxiv.org/abs/1604.01696`

Homepage: https://cs.rochester.edu/nlp/rocstories/

'Story Cloze Test' is a new commonsense reasoning framework for evaluating story understanding, story generation, and script learning. This test requires a system to choose the correct ending to a four-sentence story


### Running Story Cloze

Request the Story Cloze Test files from the [ROCStories project](https://cs.rochester.edu/nlp/rocstories/).
Put the extracted CSVs for the year you want to evaluate in one directory and keep their original filenames.

| Task | Required files | Evaluation split |
| --- | --- | --- |
| `storycloze_2016` | `cloze_test_val__spring2016 - cloze_test_ALL_val.csv` and `cloze_test_test__spring2016 - cloze_test_ALL_test.csv` | Test |
| `storycloze_2018` | `cloze_test_val__winter2018-cloze_test_ALL_val - 1 - 1.csv` | Validation |

Pass the directory with `--metadata`. It defaults to the current working directory.

```bash
lm-eval run --model hf --model_args pretrained=gpt2 \
    --tasks storycloze_2018 --metadata '{"data_dir": "/path/to/storycloze"}'
```

Use `--tasks storycloze` to run both years. The tasks read the CSVs locally using the
column order and splits from the [original dataset loader](https://huggingface.co/datasets/LSDSem/story_cloze/blob/main/story_cloze.py).

### Citation

```
@misc{mostafazadeh2016corpus,
      title={A Corpus and Evaluation Framework for Deeper Understanding of Commonsense Stories},
      author={Nasrin Mostafazadeh and
      Nathanael Chambers and
      Xiaodong He and
      Devi Parikh and
      Dhruv Batra and
      Lucy Vanderwende and
      Pushmeet Kohli and
      James Allen},
      year={2016},
      eprint={1604.01696},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

### Groups and Tasks

#### Groups

* `storycloze`

#### Tasks

* `storycloze_2016`
* `storycloze_2018`

### Checklist

For adding novel benchmarks/datasets to the library:
* [ ] Is the task an existing benchmark in the literature?
  * [ ] Have you referenced the original paper that introduced the task?
  * [ ] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?


If other tasks on this dataset are already supported:
* [ ] Is the "Main" variant of this task clearly denoted?
* [ ] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?
