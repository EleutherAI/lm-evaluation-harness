"""Regression tests for IFEval instruction checkers."""

from lm_eval.tasks.ifeval import instructions


def _section_checker(num_sections):
    checker = instructions.SectionChecker("section")
    checker.build_description(section_spliter="Section", num_sections=num_sections)
    return checker


def test_section_checker_rejects_prose_mentions():
    """Prose that merely references "Section N" is not a set of real sections (#4508)."""
    checker = _section_checker(4)
    prose = (
        "See Section 1 for his profile, Section 2 for his work, "
        "Section 3 for his skills, and Section 4 for school."
    )
    assert checker.check_following(prose) is False


def test_section_checker_accepts_plain_sections():
    checker = _section_checker(4)
    response = (
        "Section 1\nProfile.\nSection 2\nWork.\nSection 3\nSkills.\nSection 4\nSchool."
    )
    assert checker.check_following(response) is True


def test_section_checker_accepts_marked_up_headings():
    """A heading prefixed with "##", "**", ">" or a list bullet still counts."""
    checker = _section_checker(4)
    response = "## Section 1\nA.\n**Section 2**\nB.\n> Section 3\nC.\n- Section 4\nD."
    assert checker.check_following(response) is True


def test_section_checker_ignores_mid_line_mention():
    """Three real headings plus a mid-line reference to a fourth is still short."""
    checker = _section_checker(4)
    response = "Section 1\nA.\nSection 2\nB.\nSection 3\nC, see Section 4."
    assert checker.check_following(response) is False


def test_section_checker_requires_minimum_count():
    checker = _section_checker(4)
    response = "Section 1\nOnly one real heading here."
    assert checker.check_following(response) is False
