import logging
import os
import re
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np


logger = logging.getLogger(__name__)


def remove_none_pattern(input_string: str) -> tuple[str, bool]:
    """Remove the ',none' substring from the input_string if it exists at the end.

    Args:
        input_string (str): The input string from which to remove the ',none' substring.

    Returns:
        Tuple[str, bool]: A tuple containing the modified input_string with the ',none' substring removed
                          and a boolean indicating whether the modification was made (True) or not (False).
    """
    # Define the pattern to match ',none' at the end of the string
    pattern = re.compile(r",none$")

    # Use sub() to replace ',none' with an empty string
    result = re.sub(pattern, "", input_string)

    # check if the input_string changed
    removed = result != input_string

    return result, removed


def _handle_non_serializable(o: Any) -> int | str | list:
    """Handle non-serializable objects by converting them to serializable types.

    Args:
        o (Any): The object to be handled.

    Returns:
        Union[int, str, list]: The converted object. numpy booleans/integers/floats are
            converted to the corresponding Python bool/int/float, a set is converted to a
            list, and anything else is converted to str.
    """
    if isinstance(o, np.bool_):
        return bool(o)
    elif isinstance(o, np.integer):
        return int(o)
    elif isinstance(o, np.floating):
        return float(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def get_commit_from_path(repo_path: Path | str) -> str | None:
    try:
        git_folder = Path(repo_path, ".git")
        if git_folder.is_file():
            gitdir = git_folder.read_text(encoding="utf-8").splitlines()[0]
            if not gitdir.startswith("gitdir:"):
                return None
            git_folder = Path(
                git_folder.parent,
                gitdir.removeprefix("gitdir:").strip(),
            )
        if Path(git_folder, "HEAD").exists():
            head_name = (
                Path(git_folder, "HEAD")
                .read_text(encoding="utf-8")
                .split("\n")[0]
                .split(" ")[-1]
            )
            common_folder = git_folder
            common_dir_file = git_folder / "commondir"
            if common_dir_file.is_file():
                common_folder = (
                    git_folder / common_dir_file.read_text(encoding="utf-8").strip()
                )
            for folder in (git_folder, common_folder):
                head_ref = folder / head_name
                if head_ref.is_file():
                    return head_ref.read_text(encoding="utf-8").strip()
            packed_refs = common_folder / "packed-refs"
            if packed_refs.is_file():
                for line in packed_refs.read_text(encoding="utf-8").splitlines():
                    if line.startswith(("#", "^")):
                        continue
                    fields = line.split()
                    if len(fields) == 2 and fields[1] == head_name:
                        return fields[0]
            git_hash = None
        else:
            git_hash = None
    except Exception as err:  # noqa: BLE001 - metadata collection is best effort
        logger.debug(
            f"Failed to retrieve a Git commit hash from path: {repo_path!s}. Error: {err}"
        )
        return None
    return git_hash


def get_git_commit_hash():
    """
    Gets the git commit hash of your current repo (if it exists).
    Source: https://github.com/EleutherAI/gpt-neox/blob/b608043be541602170bfcfb8ec9bf85e8a0799e0/megatron/neox_arguments/neox_args.py#L42
    """
    try:
        git_hash = subprocess.check_output(["git", "describe", "--always"]).strip()  # noqa: S607
        git_hash = git_hash.decode()
    except (subprocess.CalledProcessError, FileNotFoundError):
        # FileNotFoundError occurs when git not installed on system
        git_hash = get_commit_from_path(os.getcwd())  # git hash of repo if exists
    return git_hash


def add_env_info(storage: dict[str, Any]):
    from lm_eval.utils import is_torch_available, is_transformers_available

    if is_torch_available():
        try:
            from torch.utils.collect_env import get_pretty_env_info

            pretty_env_info = get_pretty_env_info()
        except Exception as err:  # noqa: BLE001 - environment reporting must not abort evaluation
            pretty_env_info = str(err)
    else:
        pretty_env_info = "N/A (torch not installed)"

    try:
        lm_eval_version = version("lm_eval")
    except Exception as err:  # noqa: BLE001 - missing package metadata is reported as text
        lm_eval_version = str(err)

    if is_transformers_available():
        from transformers import __version__ as transformers_version
    else:
        transformers_version = "N/A"
    upper_dir_commit = get_commit_from_path(
        Path(os.getcwd(), "..")
    )  # git hash of upper repo if exists
    added_info = {
        "pretty_env_info": pretty_env_info,
        "transformers_version": transformers_version,
        "lm_eval_version": lm_eval_version,
        "upper_git_hash": upper_dir_commit,  # in case this repo is submodule
    }
    storage.update(added_info)


def add_tokenizer_info(storage: dict[str, Any], lm):
    try:
        if getattr(lm, "tokenizer", False):
            try:
                tokenizer_info = {
                    "tokenizer_pad_token": [
                        lm.tokenizer.pad_token,
                        str(lm.tokenizer.pad_token_id),
                    ],
                    "tokenizer_eos_token": [
                        lm.tokenizer.eos_token,
                        str(lm.tokenizer.eos_token_id),
                    ],
                    "tokenizer_bos_token": [
                        lm.tokenizer.bos_token,
                        str(lm.tokenizer.bos_token_id),
                    ],
                    "eot_token_id": getattr(lm, "eot_token_id", None),
                    "max_length": getattr(lm, "max_length", None),
                }
                storage.update(tokenizer_info)
            except Exception as err:  # noqa: BLE001 - third-party tokenizer metadata is optional
                logger.debug(
                    f"Logging detailed tokenizer info failed with {err}, skipping..."
                )
            # seems gguf and textsynth do not have a tokenizer
        else:
            logger.debug(
                "LM does not have a 'tokenizer' attribute, not logging tokenizer metadata to results."
            )
    except Exception:  # noqa: BLE001 - third-party tokenizer properties may raise
        logger.debug("Couldn't save tokenizer info.")
