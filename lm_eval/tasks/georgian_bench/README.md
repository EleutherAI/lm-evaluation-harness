# GeorgianBench

### Paper

GeorgianBench is a set of evaluation tasks for Georgian (ka): Georgian versions of eight widely used English benchmarks, published by Tbilisi AI Lab. There is no paper for the Georgian versions yet. According to the dataset cards, each was machine translated, then corrected by a human contractor and checked by a human validator. In December 2026 every row was read again against the English with an AI model, which also wrote most of the corrections; a native speaker reviewed part of them and decided the words that were in doubt.

| Task | Category | Evaluated split | Dataset | Original paper |
|:--|:--|:--|:--|:--|
| `arc_ka_easy`, `arc_ka_challenge` | Science questions | test | [ai2_arc-ka](https://huggingface.co/datasets/tbilisi-ai-lab/ai2_arc-ka) | [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457) |
| `boolq_ka` | Yes/no reading comprehension | validation | [boolq-ka](https://huggingface.co/datasets/tbilisi-ai-lab/boolq-ka) | [BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions](https://arxiv.org/abs/1905.10044) |
| `commonsense_qa_ka` | Commonsense reasoning | validation | [commonsense_qa-ka](https://huggingface.co/datasets/tbilisi-ai-lab/commonsense_qa-ka) | [CommonsenseQA: A Question Answering Challenge Targeting Commonsense Knowledge](https://arxiv.org/abs/1811.00937) |
| `mrpc_ka` | Paraphrase detection | test | [mrpc-ka](https://huggingface.co/datasets/tbilisi-ai-lab/mrpc-ka) | [Automatically Constructing a Corpus of Sentential Paraphrases](https://aclanthology.org/I05-5002/) |
| `openbookqa_ka` | Science questions | validation | [openbookqa-ka](https://huggingface.co/datasets/tbilisi-ai-lab/openbookqa-ka) | [Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering](https://arxiv.org/abs/1809.02789) |
| `piqa_ka` | Physical commonsense | validation | [piqa-ka](https://huggingface.co/datasets/tbilisi-ai-lab/piqa-ka) | [PIQA: Reasoning about Physical Commonsense in Natural Language](https://arxiv.org/abs/1911.11641) |
| `social_iqa_ka` | Social commonsense | validation | [social_i_qa-ka](https://huggingface.co/datasets/tbilisi-ai-lab/social_i_qa-ka) | [SocialIQA: Commonsense Reasoning about Social Interactions](https://arxiv.org/abs/1904.09728) |
| `sst2_ka` | Sentiment | validation | [sst2-ka](https://huggingface.co/datasets/tbilisi-ai-lab/sst2-ka) | [Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/) |

BoolQ, CommonsenseQA, OpenBookQA, PIQA and Social IQa have every row of the English validation split. The others are subsets: ARC-Easy 609 of 2,376 rows, ARC-Challenge 477 of 1,172 rows and MRPC 838 of 1,725 rows of the English test split, and SST-2 481 of 872 rows of the validation split. The prompts are in Georgian, so scores are not directly comparable with the English tasks.

Every prompt lists the answer options and the model is scored on the option letter, as in `commonsense_qa`. The English versions of most of these tasks score the answer text instead. In Georgian that style favoured short answers and "არა" (no) over "კი" (yes), whatever the question, so it measured the wording more than the model.

### Groups, Tags, and Tasks

#### Tags

* `georgian_bench`: runs all the tasks listed above.

Georgian is also covered by `belebele_kat_Geor`, `multiblimp_kat`, INCLUDE and Global PIQA, which can be run alongside this tag.

### Checklist

For adding novel benchmarks/datasets to the library:

* [x] Is the task an existing benchmark in the literature?
  * [x] Have you referenced the original paper that introduced the task?
  * [ ] If yes, does the original paper provide a reference implementation? If so, have you checked against the reference implementation and documented how to run such a test?

If other tasks on this dataset are already supported:

* [x] Is the "Main" variant of this task clearly denoted?
* [x] Have you provided a short sentence in a README on what each new variant adds / evaluates?
* [ ] Have you noted which, if any, published evaluation setups are matched by this variant?
