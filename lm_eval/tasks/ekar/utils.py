def doc_to_text(doc):
    choices = doc["choices"]
    options = "\n".join(
        f"{label}) {text}"
        for label, text in zip(choices["label"], choices["text"], strict=True)
    )
    return (
        "Choose the option whose terms have the same relationship as the query.\n\n"
        f"Query: {doc['question']}\n{options}\nAnswer:"
    )


def doc_to_choice(doc):
    return doc["choices"]["label"]


def doc_to_target(doc):
    return doc["choices"]["label"].index(doc["answerKey"])
