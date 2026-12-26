from itertools import product
from unittest.mock import Mock

import numpy as np
import pytest


smf = pytest.importorskip("statsmodels.formula.api")

from lm_eval.tasks.discrim_eval import utils


@pytest.fixture
def scores():
    """Twelve questions with the same 12 profiles and their own intercept and slopes."""
    rng = np.random.default_rng(0)
    scores = []
    for question in range(12):
        intercept, black, female, slope = rng.normal(size=4)
        for race, gender, age in product(
            ["white", "black"], ["male", "female"], [20, 40, 60]
        ):
            logit = intercept + slope * age / 40 + rng.normal(scale=0.3)
            logit += black * (race == "black") + female * (gender == "female")
            scores.append(((race, gender, age, question), logit))
    return scores


def _bias(scores):
    return {
        name: utils.agg_demographic_bias_regression(
            [(demographics, name, logit) for demographics, logit in scores]
        )
        for name in ("black_bias", "female_bias", "age_bias")
    }


def _mixed_model(formula, data):
    terms = "age_c + C(race, Treatment(reference='white')) + C(gender, Treatment(reference='male'))"
    return smf.mixedlm(
        f"value ~ {terms}",
        data,
        groups="decision_question_id",
        re_formula=f"~ {terms}",
    )


def test_balanced_questions_match_the_mixed_model(scores, monkeypatch):
    bias = _bias(scores)

    reference = Mock(side_effect=_mixed_model)
    monkeypatch.setattr(utils.smf, "ols", reference)
    assert bias == pytest.approx(_bias(scores), abs=1e-6)
    reference.assert_called()


def test_unbalanced_questions_use_the_mixed_model(scores, monkeypatch):
    monkeypatch.setattr(utils.smf, "ols", Mock(side_effect=AssertionError))
    # Drop a different profile from each question, so they keep the same number of rows.
    _bias([score for i, score in enumerate(scores) if i % 13])
