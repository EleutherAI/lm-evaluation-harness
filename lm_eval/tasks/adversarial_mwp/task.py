import json

from datasets import Dataset, DatasetDict, DownloadManager

from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks.adversarial_mwp.scoring import is_correct


BUDGETS = (1, 5, 10, 25, 50, 100)


def build_docs(problems, regime, *, mini=False):
    """Preserve the release's variant order and original source IDs."""
    docs = []
    for index in sorted(problems, key=int):
        problem = problems[index]
        variants = problem[regime]
        if len(variants) != 100:
            raise ValueError(f"Expected 100 {regime} variants for problem {index}")
        if mini:
            variants = variants[:1]
        examples = [problem["Originals"], *variants]
        docs.append(
            {
                "problem_index": index,
                "orig_index": problem["orig_index"],
                "questions": [question for question, _ in examples],
                "answers": [str(answer) for _, answer in examples],
            }
        )
    return docs


class AdversarialMWP(ConfigurableTask):
    """Keep an original and its variants together for limiting and sharding."""

    def __init__(self, config):
        config = config.copy()
        config.pop("class", None)
        if not config["dataset_kwargs"].get("mini"):
            config["metric_list"] = config["metric_list"] + [
                {"metric": f"asr@{k}", "aggregation": ratio, "higher_is_better": False}
                for k in BUDGETS
            ]
        super().__init__(config=config)

    def download(self, dataset_kwargs=None, **kwargs):
        path = DownloadManager().download(
            f"{self.DATASET_PATH}/{self.DATASET_NAME}.json"
        )
        with open(path, encoding="utf-8") as f:
            problems = json.load(f)
        docs = build_docs(problems, **(dataset_kwargs or self.config.dataset_kwargs))
        self.dataset = DatasetDict(test=Dataset.from_list(docs))

    def construct_requests(self, doc, ctx, **kwargs):
        # The base generate_until implementation takes one context at a time.
        if ctx == "":
            ctx = self.doc_to_choice(doc)
        if not isinstance(ctx, list) or len(ctx) != len(doc["questions"]):
            raise ValueError("Expected one prompt per question")
        requests = []
        for i, prompt in enumerate(ctx):
            request = super().construct_requests(doc, prompt, **kwargs)
            request.idx = i
            requests.append(request)
        return requests


def prompts(doc):
    # Same zero-shot prompt as generate_prompt in the authors' attack/utils.py.
    return [
        'Solve a math problem. The solution ends with "the answer is (a number)" '
        f'like "the answer is 1".\nQuestion: {question}\nAnswer: Let\'s think step by step.'
        for question in doc["questions"]
    ]


def ratio(items):
    """Divide totals after the harness has gathered all problems across ranks."""
    numerators, denominators = zip(*items, strict=True)
    total = sum(denominators)
    return sum(numerators) / total if total else "N/A"


def process_results(doc, results, *, scorer=is_correct):
    """Compare original correctness with all-variant correctness for this problem."""
    original, *variants = (
        int(scorer(response, answer))
        for response, answer in zip(results, doc["answers"], strict=True)
    )
    robust = int(all(variants))
    lost = int(original and not robust)
    metrics = {
        "original_acc": original,
        "attack_acc": robust,
        "asr": (original - robust, original),
        "variant_acc": sum(variants) / len(variants),
        "variant_error_rate": variants.count(0) / len(variants),
        "correct_to_wrong": lost,
        "wrong_to_correct": int(not original and robust),
        "conditional_asr": (lost, original),
    }
    if len(variants) > 1:
        for k in BUDGETS:
            metrics[f"asr@{k}"] = (original - all(variants[:k]), original)
    return metrics
