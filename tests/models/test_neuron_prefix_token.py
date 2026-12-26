from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from lm_eval.models.neuron_optimum import NEURON_HF


class TestNeuronPrefixToken(TestCase):
    def make_model(self, bos_token_id, eos_token_id, tokens=()):
        # Bypass the hardware/model-loading constructor. Exercise the actual
        # token selection and request preparation, mocking only tokenization
        # and the eventual model scoring call.
        model = object.__new__(NEURON_HF)
        model.tokenizer = SimpleNamespace(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            encode=Mock(return_value=list(tokens)),
        )
        model.add_bos_token = False
        model.model = SimpleNamespace(max_length=4)
        model.cache_hook = Mock()
        model._loglikelihood_tokens = Mock(return_value=[(-1.25, True)])
        return model

    def test_zero_bos_is_not_missing(self):
        model = self.make_model(0, 2)
        self.assertEqual(model.prefix_token_id, 0)

    def test_nonzero_bos_takes_precedence(self):
        model = self.make_model(1, 2)
        self.assertEqual(model.prefix_token_id, 1)

    def test_missing_bos_falls_back_to_eos(self):
        model = self.make_model(None, 2)
        self.assertEqual(model.prefix_token_id, 2)

    def test_missing_bos_can_fall_back_to_zero_eos(self):
        model = self.make_model(None, 0)
        self.assertEqual(model.prefix_token_id, 0)

    def test_empty_context_uses_zero_bos(self):
        model = self.make_model(0, 2, [4, 5])
        request = SimpleNamespace(args=("", "answer"))

        result = model.loglikelihood([request], disable_tqdm=True)

        self.assertEqual(result, [(-1.25, True)])
        model._loglikelihood_tokens.assert_called_once_with(
            [(("", "answer"), [0], [4, 5])], disable_tqdm=True
        )

    def test_prefixed_continuation_does_not_score_bos(self):
        model = self.make_model(0, 2, [0, 4, 5])
        request = SimpleNamespace(args=("", "answer"))

        model.loglikelihood([request], disable_tqdm=True)

        model._loglikelihood_tokens.assert_called_once_with(
            [(("", "answer"), [0], [4, 5])], disable_tqdm=True
        )

    def test_rolling_likelihood_uses_zero_bos(self):
        model = self.make_model(0, 2, [4, 5, 6])
        request = SimpleNamespace(args=("answer",))

        result = model.loglikelihood_rolling([request], disable_tqdm=True)

        self.assertEqual(result, [-1.25])
        model._loglikelihood_tokens.assert_called_once_with(
            [(None, [0], [4, 5, 6])],
            disable_tqdm=True,
            override_bs=None,
        )
