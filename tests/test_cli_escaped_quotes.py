import argparse

import pytest

from lm_eval._cli.utils import MergeDictAction, key_val_to_dict


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            r'note="say \"hi, there\"",temperature=0.25',
            {"note": 'say "hi, there"', "temperature": 0.25},
        ),
        (r"note='it\'s, fine',enabled=true", {"note": "it's, fine", "enabled": True}),
        (r'path="C:\\",temperature=0', {"path": "C:\\", "temperature": 0}),
        (
            r'notes=["say \"hi, there\"", "next"],seed=3',
            {"notes": ['say "hi, there"', "next"], "seed": 3},
        ),
        (r'note="a\\\",b",seed=3', {"note": 'a\\",b', "seed": 3}),
        ('note="plain, text",seed=3', {"note": "plain, text", "seed": 3}),
    ],
)
def test_escaped_quotes_preserve_argument_boundaries(value, expected):
    assert key_val_to_dict(value) == expected


def test_merge_dict_action_preserves_escaped_stop_text():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_kwargs", nargs="+", action=MergeDictAction)

    args = parser.parse_args(
        ["--gen_kwargs", r'until="say \"done, now\"",temperature=0']
    )

    assert args.gen_kwargs == {"until": 'say "done, now"', "temperature": 0}
