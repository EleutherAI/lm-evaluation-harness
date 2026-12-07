from lm_eval.config.task import TaskConfig


def test_task_configuration_does_not_mutate_caller_generation_options():
    options = {"temperature": "0.25", "max_gen_toks": 32}
    config = TaskConfig(generation_kwargs=options, fewshot_delimiter="<END>")

    assert config.generation_kwargs == {
        "temperature": 0.25,
        "max_gen_toks": 32,
        "until": ["<END>"],
    }
    assert options == {"temperature": "0.25", "max_gen_toks": 32}


def test_shared_generation_options_keep_each_tasks_default_stop_sequence():
    options = {"temperature": 0}
    first = TaskConfig(generation_kwargs=options, fewshot_delimiter="<FIRST>")
    second = TaskConfig(generation_kwargs=options, fewshot_delimiter="<SECOND>")

    assert first.generation_kwargs["until"] == ["<FIRST>"]
    assert second.generation_kwargs["until"] == ["<SECOND>"]


def test_reconfiguring_one_task_does_not_change_another_tasks_options():
    options = {"temperature": 0, "until": ["<END>"]}
    first = TaskConfig(generation_kwargs=options)
    second = TaskConfig(generation_kwargs=options)
    first.generation_kwargs["max_gen_toks"] = 16

    assert "max_gen_toks" not in second.generation_kwargs
    assert "max_gen_toks" not in options


def test_explicit_stop_sequence_is_preserved():
    options = {"temperature": "0.5", "until": ["<CUSTOM>"]}
    config = TaskConfig(generation_kwargs=options, fewshot_delimiter="<DEFAULT>")
    assert config.generation_kwargs["until"] == ["<CUSTOM>"]
    assert config.generation_kwargs["temperature"] == 0.5
