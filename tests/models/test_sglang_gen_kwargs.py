from lm_eval.models.sglang_causallms import SGLangLM


def test_do_sample_false_forces_greedy_temperature():
    out = SGLangLM.modify_gen_kwargs({"do_sample": False, "temperature": 0.7})
    assert out["temperature"] == 0.0
    assert "do_sample" not in out


def test_temperature_kept_when_sampling():
    assert SGLangLM.modify_gen_kwargs({"temperature": 0.7})["temperature"] == 0.7
    out = SGLangLM.modify_gen_kwargs({"do_sample": True, "temperature": 0.7})
    assert out["temperature"] == 0.7


def test_temperature_defaults_to_greedy():
    assert SGLangLM.modify_gen_kwargs({})["temperature"] == 0.0
