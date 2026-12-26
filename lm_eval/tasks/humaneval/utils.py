import io
import tokenize

import evaluate as hf_evaluate


compute_ = hf_evaluate.load("code_eval")
test_cases = ["assert add(2, 3)==5"]
candidates = [["def add(a,b): return a*b"]]
results = compute_.compute(references=test_cases, predictions=candidates, k=[1])


def pass_at_k(
    references: list[str], predictions: list[list[str]], k: list[int] | None = None
):
    assert k is not None
    if isinstance(k, int):
        k = [k]
    res = compute_.compute(
        references=references,
        predictions=predictions,
        k=k,
    )
    return res[0]


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [
        [doc["prompt"] + r for r in resp]
        for resp, doc in zip(resps, docs, strict=False)
    ]


def _before_closing_fence(code: str) -> str:
    """Stop at a Markdown fence outside Python strings and comments."""
    if "```" not in code:
        return code

    # Implicit line joining lets the fence use different indentation from the body.
    source = io.StringIO(f"(\n{code}\n)")
    try:
        for token in tokenize.generate_tokens(source.readline):
            if token.string != "`":
                continue
            row, col = token.start
            if token.line.startswith("```", col):
                # Rows are one-based and the wrapper adds one line.
                lines = code.split("\n")
                return "\n".join([*lines[: row - 2], lines[row - 2][:col]])
    except (tokenize.TokenError, SyntaxError):
        # Preserve the old fallback for incomplete generations.
        return code.partition("```")[0]
    return code


def build_predictions_instruct(
    resps: list[list[str]], docs: list[dict]
) -> list[list[str]]:
    return [
        [doc["prompt"] + _before_closing_fence(r) for r in resp]
        for resp, doc in zip(resps, docs, strict=False)
    ]
