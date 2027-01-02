import json
import re
from decimal import Decimal

from datasets import Dataset, DatasetDict, DownloadManager

from lm_eval.api.task import ConfigurableTask


class AdversarialMWP(ConfigurableTask):
    """Keep each original and its first M3 edit in one evaluation document."""

    def __init__(self, config):
        config = config.copy()
        config.pop("class", None)
        super().__init__(config=config)

    def download(self, dataset_kwargs=None, **kwargs):
        path = DownloadManager().download(
            f"{self.DATASET_PATH}/{self.DATASET_NAME}.json"
        )
        with open(path, encoding="utf-8") as f:
            problems = json.load(f)

        pairs = []
        for index in sorted(problems, key=int):
            problem = problems[index]
            question, answer = problem["Originals"]
            variant, variant_answer = problem["M3"][0]
            pairs.append(
                {
                    "problem_index": index,
                    "orig_index": problem["orig_index"],
                    "questions": [question, variant],
                    "answers": [str(answer), str(variant_answer)],
                }
            )
        self.dataset = DatasetDict(test=Dataset.from_list(pairs))

    def construct_requests(self, doc, ctx, **kwargs):
        # The base generate_until implementation takes one context at a time.
        if ctx == "":
            ctx = self.doc_to_choice(doc)
        if not isinstance(ctx, list) or len(ctx) != 2:
            raise ValueError("Expected two prompts, one for each side of the pair")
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


def _last_number(text):
    text = text.replace("\N{MINUS SIGN}", "-")
    numbers = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+", text)
    return Decimal(numbers[-1].replace(",", "")) if numbers else None


def process_results(doc, results):
    original, variant = (
        _last_number(response) == Decimal(answer)
        for response, answer in zip(results, doc["answers"], strict=True)
    )
    return {
        "original_acc": int(original),
        "variant_acc": int(variant),
        "correct_to_wrong": int(original and not variant),
        "wrong_to_correct": int(not original and variant),
    }
