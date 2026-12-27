### Paper

Question Answering dataset based on aggregated user queries from Google Search.

Homepage: https://research.google/pubs/natural-questions-a-benchmark-for-question-answering-research/

Homepage: [google-research-datasets/natural-questions@master/nq_open](https://github.com/google-research-datasets/natural-questions/tree/master/nq_open)

Paper: [aclanthology.org/P19-1612](https://aclanthology.org/P19-1612/)

Derived from the Natural Questions dataset, introduced in https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/1f7b46b5378d757553d3e92ead36bda2e4254244.pdf .


### Citation

```
@article{47761,
title	= {Natural Questions: a Benchmark for Question Answering Research},
author	= {Tom Kwiatkowski and Jennimaria Palomaki and Olivia Redfield and Michael Collins and Ankur Parikh and Chris Alberti and Danielle Epstein and Illia Polosukhin and Matthew Kelcey and Jacob Devlin and Kenton Lee and Kristina N. Toutanova and Llion Jones and Ming-Wei Chang and Andrew Dai and Jakob Uszkoreit and Quoc Le and Slav Petrov},
year	= {2019},
journal	= {Transactions of the Association of Computational Linguistics}}
```

### Tasks

* `nq_open`

### Changelog

* v5.0: generation stops at a line break only, not at the first `.` or `,`. A reply counts if the whole line or the part before its first `.` or `,` is an accepted answer. Before, 310 of the 3,610 validation questions (8.6%) could not be answered, because every accepted answer has a `.` or `,` inside (`R. H. Thomson`). Replies that counted before still count.
