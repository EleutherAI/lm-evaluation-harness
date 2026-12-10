import shutil
import subprocess

import pytest

from lm_eval.loggers.utils import get_commit_from_path


GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(GIT is None, reason="requires git")


def _git(directory, *args):
    return subprocess.run(  # noqa: S603 - fixed Git commands against temporary test repos
        [GIT, "-C", str(directory), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "source repo"
    root.mkdir()
    _git(root, "init", "--initial-branch=main")
    _git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        "Initial commit",
    )
    return root, _git(root, "rev-parse", "HEAD")


def test_loose_branch_reference(repository):
    root, expected = repository
    assert get_commit_from_path(root) == expected


def test_packed_branch_reference(repository):
    root, expected = repository
    _git(root, "pack-refs", "--all", "--prune")
    assert not (root / ".git" / "refs" / "heads" / "main").exists()
    assert get_commit_from_path(root) == expected


@pytest.mark.parametrize("packed", [False, True])
def test_linked_worktree_uses_common_refs_and_accepts_spaces(
    repository, tmp_path, packed
):
    root, expected = repository
    linked = tmp_path / "linked worktree"
    _git(root, "worktree", "add", "-b", "linked", str(linked))
    if packed:
        _git(root, "pack-refs", "--all", "--prune")
    assert get_commit_from_path(linked) == expected


def test_loose_reference_takes_precedence_over_packed_reference(repository):
    root, old_commit = repository
    _git(root, "pack-refs", "--all", "--prune")
    _git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        "Next commit",
    )
    expected = _git(root, "rev-parse", "HEAD")
    assert expected != old_commit
    assert get_commit_from_path(root) == expected


def test_missing_repository_returns_none(tmp_path):
    assert get_commit_from_path(tmp_path) is None
