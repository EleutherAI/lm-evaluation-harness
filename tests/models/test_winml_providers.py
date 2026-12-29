"""Exercise WinML provider selection without Windows, GenAI or model weights."""

from unittest.mock import Mock, call

from lm_eval.models.winml import WindowsML


def _winml(provider, *, registered):
    # Skip model loading and isolate the Windows-only operations. Keep the
    # real ONNX Runtime GenAI provider selection in the call path.
    lm = WindowsML.__new__(WindowsML)
    lm.execution_provider = provider
    lm.provider_options = {"device_id": 2}
    lm._fix_winrt_runtime = Mock()
    lm._register_winml_providers_to_genai = Mock(return_value=registered)
    lm._log_winml_devices = Mock()
    return lm


def test_winml_registration_respects_explicit_provider_options():
    lm = _winml("DML", registered=True)
    config = Mock()

    lm._select_ep(config)

    lm._register_winml_providers_to_genai.assert_called_once_with()
    lm._log_winml_devices.assert_called_once_with()
    assert config.method_calls == [
        call.clear_providers(),
        call.append_provider("DML"),
        call.set_provider_option("DML", "device_id", "2"),
    ]


def test_winml_failed_registration_keeps_requested_accelerator():
    lm = _winml("cuda", registered=False)
    config = Mock()

    lm._select_ep(config)

    lm._register_winml_providers_to_genai.assert_called_once_with()
    lm._log_winml_devices.assert_not_called()
    assert config.method_calls == [
        call.clear_providers(),
        call.append_provider("cuda"),
        call.set_provider_option("cuda", "device_id", "2"),
    ]


def test_winml_failed_registration_preserves_export_defaults():
    lm = _winml(None, registered=False)
    config = Mock()

    lm._select_ep(config)

    assert config.method_calls == []


def test_winml_explicit_cpu_clears_export_providers_after_registration():
    lm = _winml("CPUExecutionProvider", registered=True)
    config = Mock()

    lm._select_ep(config)

    assert config.method_calls == [call.clear_providers()]
