from types import SimpleNamespace

import pytest
import torch

from lm_eval.models.hf_steered import steer


def test_failed_setup_leaves_no_steering_on_the_model():
    base = torch.nn.Sequential(torch.nn.Identity())
    model = SimpleNamespace(base_model=base)
    inputs = torch.tensor([2.0])
    baseline = base(inputs)
    hooks = {"0": lambda out: out + 1, "missing": lambda out: out}

    with pytest.raises(ValueError, match="hookpoints"), steer(model, hooks):
        pytest.fail("An unknown hookpoint should prevent entry")

    torch.testing.assert_close(base(inputs), baseline)


def test_failed_setup_preserves_outer_steering():
    base = torch.nn.Sequential(torch.nn.Identity())
    model = SimpleNamespace(base_model=base)
    inputs = torch.tensor([2.0])
    hooks = {"0": lambda out: out + 1, "missing": lambda out: out}

    with steer(model, {"0": lambda out: out * 3}):
        with pytest.raises(ValueError, match="hookpoints"), steer(model, hooks):
            pytest.fail("An unknown hookpoint should prevent entry")
        torch.testing.assert_close(base(inputs), inputs * 3)

    torch.testing.assert_close(base(inputs), inputs)
