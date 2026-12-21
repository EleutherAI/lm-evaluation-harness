# The JGLUE loading script stored the label as a ClassLabel with these names, in this order;
# doc_to_choice lists the same relations (含意, 矛盾, 中立) in the same order.
LABELS = ["entailment", "contradiction", "neutral"]


def process_docs(dataset):
    def _label_to_index(doc):
        doc["label"] = LABELS.index(doc["label"])
        return doc

    return dataset.map(_label_to_index)
