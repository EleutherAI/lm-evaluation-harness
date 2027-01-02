import datasets


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Drop pairs whose grammatical and ungrammatical sentences are the same string.

    In such a pair both choices get the same log-likelihood, the tie goes to the
    first choice (the gold one), and the pair is always scored as correct.
    """
    return dataset.filter(lambda doc: doc["sentence_good"] != doc["sentence_bad"])
