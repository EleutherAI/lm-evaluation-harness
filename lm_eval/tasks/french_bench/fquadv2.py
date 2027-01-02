from lm_eval.tasks.french_bench.utils import exact, f1


def _answers(doc):
    return doc["answers"]["text"] or ["Impossible"]


def doc_to_target(doc):
    # Few-shot examples need a single answer.
    return _answers(doc)[0]


def process_results(doc, results):
    # FQuAD scores against the best reference. A partial F1 is still fractional.
    answers = _answers(doc)
    return {
        "exact": max(exact(results, [answer]) for answer in answers),
        "f1": max(f1(results, [answer]) for answer in answers),
    }


def process_results_has_ans(doc, results):
    scores = process_results(doc, results)
    # FrenchBench computes ROUGE-1 against the first extractive span.
    scores["rouge1"] = [doc_to_target(doc), results[0]]
    return scores
