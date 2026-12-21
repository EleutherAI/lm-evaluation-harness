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


def test_explicit_stop_sequence_is_preserved():
    options = {"temperature": "0.5", "until": ["<CUSTOM>"]}
    config = TaskConfig(generation_kwargs=options, fewshot_delimiter="<DEFAULT>")
    assert config.generation_kwargs["until"] == ["<CUSTOM>"]
    assert config.generation_kwargs["temperature"] == 0.5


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


def test_group_level_generation_options_are_not_shared_between_children(
    tmp_path, monkeypatch
):
    import lm_eval.tasks._factory as factory
    from lm_eval.tasks import TaskManager

    for name, delimiter in (("iso_a", "<A>"), ("iso_b", "<B>")):
        (tmp_path / f"{name}.yaml").write_text(
            f"task: {name}\n"
            "dataset_path: dummy\n"
            "output_type: generate_until\n"
            "test_split: test\n"
            'doc_to_text: "{{q}}"\n'
            'doc_to_target: "{{a}}"\n'
            f'fewshot_delimiter: "{delimiter}"\n'
        )
    (tmp_path / "iso_group.yaml").write_text(
        "group: iso_group\n"
        "task:\n"
        "  - iso_a\n"
        "  - iso_b\n"
        "generation_kwargs:\n"
        "  max_gen_toks: 8\n"
    )

    # Stand in for ConfigurableTask so no dataset is downloaded; only the
    # config handed to each child by the group matters here.
    configs = {}

    class StubTask:
        def __init__(self, config):
            fields = TaskConfig.__dataclass_fields__
            self.config = TaskConfig(**{k: v for k, v in config.items() if k in fields})
            self.task_name = self.config.task
            configs[self.task_name] = self.config

    monkeypatch.setattr(factory, "ConfigurableTask", StubTask)

    TaskManager(include_path=str(tmp_path), include_defaults=False).load(["iso_group"])

    assert configs["iso_a"].generation_kwargs == {"max_gen_toks": 8, "until": ["<A>"]}
    assert configs["iso_b"].generation_kwargs == {"max_gen_toks": 8, "until": ["<B>"]}
