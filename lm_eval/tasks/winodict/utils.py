def doc_to_choice(doc):
    prefix = doc["sentence"].split("_", 1)[0]
    return [prefix + doc["option1"], prefix + doc["option2"]]


def doc_to_target(doc):
    suffix = doc["sentence"].split("_", 1)[1]
    return f"{suffix} {doc['definition']}"
