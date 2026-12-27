"""TurkMorfBench scoring for lm-evaluation-harness.

Each candidate is scored by its log-likelihood given the prompt, divided by the
candidate's length in *characters* (not bytes). This matches the reference
scorer (`turkmorfbench.olcum`). The harness's built-in `acc_norm` divides by
UTF-8 bytes; Turkish letters ç, ğ, ı, ö, ş, ü take two bytes each, so byte
normalisation would score candidates differently depending on which letters
they contain.
"""


def process_results(doc, results):
    lls = [r[0] for r in results]
    choices = doc["secenek"]
    scores = [ll / max(1, len(c)) for ll, c in zip(lls, choices, strict=True)]
    pred = max(range(len(scores)), key=lambda i: scores[i])
    return {"acc": float(pred == doc["altin_sira"])}
