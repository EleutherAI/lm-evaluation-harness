import pytest

from lm_eval.tasks.aime.utils import process_results


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Her walking rate is $3$. The total is $204$.", 1),
        ("An earlier result was $204$. The total is $180$.", 0),
        ("The total is $$204$$.", 1),
        ("Her walking rate is $3$. The total is $$204$$.", 1),
        ("An earlier value was $204$. The total is $$180$$.", 0),
        ("An earlier value was $204$. The total is $$180$.", 0),
        (r"Leaving \$3 aside, the total is $204$.", 1),
        ("The total is $204$.", 1),
        ("204", 1),
        ("An earlier result was $204$. The total is $180.", 0),
        (r"Therefore $\boxed{204}$. Check: $180+24$.", 1),
        (r"Earlier $204$. Therefore $$\boxed{180}$$.", 0),
    ],
)
def test_aime_inline_math_uses_final_complete_span(response, expected):
    # The answer to 2024 AIME I Problem 1 is 204.
    assert process_results({"Answer": 204}, [response]) == {"exact_match": expected}
