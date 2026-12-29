from ast import literal_eval


def doc_to_text(doc):
    choices = literal_eval(doc["choices"])
    options = "\n".join(
        f"{letter}. {choice}" for letter, choice in zip("ABCD", choices, strict=True)
    )
    return (
        f"Course: {doc['course']}\n"
        "Assume Swiss law unless the course or question indicates another jurisdiction.\n"
        "Choose the one correct option.\n\n"
        f"{doc['question']}\n\n{options}\nAnswer:"
    )
