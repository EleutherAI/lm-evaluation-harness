from lm_eval.utils import weighted_f1_score  # noqa: F401 - referenced by the task YAML


def doc_to_target(doc):
    replacements = {0: "true", 1: "inconclusive", 2: "false"}
    return replacements[doc["label"]]
