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


def test_changing_one_tasks_stop_sequences_does_not_change_shared_options():
    options = {"temperature": 0, "until": ["<END>"]}
    first = TaskConfig(generation_kwargs=options)
    second = TaskConfig(generation_kwargs=options)

    first.generation_kwargs["until"].append("<FIRST>")

    assert first.generation_kwargs["until"] == ["<END>", "<FIRST>"]
    assert second.generation_kwargs["until"] == ["<END>"]
    assert options["until"] == ["<END>"]


def test_changing_caller_stop_sequences_does_not_change_existing_tasks():
    options = {"temperature": 0, "until": ["<END>"]}
    first = TaskConfig(generation_kwargs=options)
    second = TaskConfig(generation_kwargs=options)

    options["until"].append("<CALLER>")

    assert first.generation_kwargs["until"] == ["<END>"]
    assert second.generation_kwargs["until"] == ["<END>"]
    assert options["until"] == ["<END>", "<CALLER>"]


def test_nested_generation_options_are_isolated_between_tasks_and_caller():
    options = {
        "temperature": 0,
        "until": ["<END>"],
        "bad_words_ids": [[1, 2], [3]],
    }
    first = TaskConfig(generation_kwargs=options)
    second = TaskConfig(generation_kwargs=options)

    first.generation_kwargs["bad_words_ids"][0].append(4)
    options["bad_words_ids"][1].append(5)

    assert first.generation_kwargs["bad_words_ids"] == [[1, 2, 4], [3]]
    assert second.generation_kwargs["bad_words_ids"] == [[1, 2], [3]]
    assert options["bad_words_ids"] == [[1, 2], [3, 5]]
