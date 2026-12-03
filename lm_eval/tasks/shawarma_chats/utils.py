import datasets


DIALECTS = {
    "msa": "العربية الفصحى",
    "egyptian": "اللهجة المصرية",
    "maghrebi": "اللهجة المغاربية",
}


# Train rows whose Wikipedia passage is also used by a test item; kept out of the few-shot pool.
SHARED_WITH_TEST = {
    "train-00932",
    "train-03521",
    "train-11814",
    "train-11826",
    "train-15362",
    "train-15903",
    "train-17035",
    "train-23719",
    "train-28278",
}


def _subset(name):
    def _process(dataset: datasets.Dataset) -> datasets.Dataset:
        return dataset.filter(
            lambda d: d["dialect"] == name and d["id"] not in SHARED_WITH_TEST
        )

    return _process


process_msa = _subset("msa")
process_egyptian = _subset("egyptian")
process_maghrebi = _subset("maghrebi")


def doc_to_text(doc):
    return (
        f"حوّل النص التالي إلى حوار طبيعي من ست جمل بين شخصين (A و B) بـ{DIALECTS[doc['dialect']]}.\n"
        f"النص: {doc['context']}\n"
        "الحوار:\n"
    )


def doc_to_target(doc):
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in doc["dialogue"])
