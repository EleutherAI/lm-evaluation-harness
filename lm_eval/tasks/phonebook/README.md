# Phonebook Lookup

### Paper

Title: `Lost in the Middle: How Language Models Use Long Contexts`

Abstract: `A synthetic task where a language model must find a phone number associated with a specific name within a long list of name–number pairs. It tests retrieval from long contexts and how performance varies with the position of the target entry (beginning, middle, end), as introduced in the "Lost in the Middle" analysis of long-context use.`

Homepage: https://github.com/nelson-liu/lost-in-the-middle

### Citation

```bibtex
@article{liu2023lost,
    title={Lost in the Middle: How Language Models Use Long Contexts},
    author={Liu, Nelson F. and Lin, Kevin and Hewitt, John and Paranjape, Ashwin and Bevilacqua, Michele and Petroni, Fabio and Liang, Percy},
    journal={arXiv preprint arXiv:2307.03172},
    year={2023}
}
```

### Task Description

Each instance presents a phonebook of `num_entries` lines of the form `Name: <name>, Phone: <phone>` and asks for the phone number of a specific person. The target entry appears at the beginning, the middle, or the end of the list; the distractors are unique names with random phone numbers.

The contexts are generated **deterministically from a per-document seed** (see `utils.py`), so no external dataset download is required: the task only materializes the entries on the fly.

### Groups and Tasks

#### Groups

- `phonebook`: all variants
- Individual tasks: `phonebook_1k` ... `phonebook_200k`

#### Variants

| task | entries | approx. context |
| --- | ---: | ---: |
| `phonebook_1k` | 50 | 1k tokens |
| `phonebook_5k` | 250 | 5k tokens |
| `phonebook_10k` | 500 | 10k tokens |
| `phonebook_25k` | 1,250 | 25k tokens |
| `phonebook_50k` | 2,500 | 50k tokens |
| `phonebook_100k` | 5,000 | 100k tokens |
| `phonebook_200k` | 10,000 | 200k tokens |

Each variant has 90 test documents: 30 with the target at the beginning, 30 in the middle, and 30 at the end.

### Evaluation

- `acc`: exact-match accuracy on the phone number.
- `acc_beginning`, `acc_middle`, `acc_end`: accuracy restricted to documents where the target is at that position (`nanmean` aggregation, so the position subsets are scored independently).

### Implementation Notes

- Names are drawn from deterministic pools of 200 first and 200 last names; distractors are sampled without replacement so every entry is unique.
- Phone numbers follow the `XXX-XXX-XXXX` format.
- `max_gen_toks` is 32 with `until: ["\n"]`, so generation stops at the end of the answer line.
