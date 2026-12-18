def process_docs(dataset):
    """Yield one row per question, with the fields the JGLUE loading script produced."""

    def _flatten(batch):
        rows = {
            "id": [],
            "title": [],
            "context": [],
            "question": [],
            "answers": [],
            "is_impossible": [],
        }
        for title, paragraphs in zip(batch["title"], batch["paragraphs"], strict=True):
            for paragraph in paragraphs:
                for qa in paragraph["qas"]:
                    rows["id"].append(qa["id"])
                    rows["title"].append(title)
                    rows["context"].append(paragraph["context"])
                    rows["question"].append(qa["question"])
                    rows["answers"].append(
                        {
                            "text": [answer["text"] for answer in qa["answers"]],
                            "answer_start": [
                                answer["answer_start"] for answer in qa["answers"]
                            ],
                        }
                    )
                    rows["is_impossible"].append(qa["is_impossible"])
        return rows

    return dataset.map(_flatten, batched=True, remove_columns=dataset.column_names)
