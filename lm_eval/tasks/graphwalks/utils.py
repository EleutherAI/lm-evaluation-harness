import re

import datasets


def load_dataset(**kwargs):
    """
    Load the graphwalks dataset with specific data file.

    Args:
        kwargs: Must contain 'data_file' key specifying which parquet file to load

    Returns:
        Dictionary with 'train' split containing the dataset
    """
    data_file = kwargs.get("data_file")
    if not data_file:
        raise ValueError("data_file must be specified in dataset_kwargs")

    dataset = datasets.load_dataset(
        "openai/graphwalks", data_files=data_file, split="train"
    )
    return {"train": dataset}


def extract_answer_list(response: str) -> tuple[list[str], bool]:
    """
    Extract the answer list from a model response.

    Args:
        response: The model's generated response

    Returns:
        Tuple of (list of nodes, is_error)
        - list of nodes: extracted node IDs
        - is_error: True if parsing failed, False otherwise
    """
    # Get the very last line of the response (strip trailing newlines first)
    line = response.rstrip("\n").split("\n")[-1]

    # Check if formatted correctly
    if "Final Answer:" not in line:
        return [], True

    # Extract the list part using regex with capturing group
    match = re.search(r"Final Answer:\s*\[(.*)\]", line)
    if match:
        # Extract content between brackets using group(1)
        bracket_content = match.group(1)
        # Handle empty list case
        if not bracket_content.strip():
            return [], False
        # Split by comma and clean up whitespace and quotes
        result_list = [
            item.strip().strip("'\"")
            for item in bracket_content.split(",")
            if item.strip()
        ]
        return result_list, False
    else:
        return [], True


def extract_answer_list_flexible(response: str) -> tuple[list[str], bool]:
    """
    Extract the answer list from a model response (flexible version).
    Searches backwards through all lines to find "Final Answer:" pattern.
    More lenient than extract_answer_list which only checks the last line.

    Args:
        response: The model's generated response

    Returns:
        Tuple of (list of nodes, is_error)
        - list of nodes: extracted node IDs
        - is_error: True if parsing failed, False otherwise
    """
    lines = response.rstrip("\n").split("\n")
    for line in reversed(lines):
        match = re.search(r"Final Answer:\s*\[(.*)\]", line)
        if match:
            # Extract content between brackets using group(1)
            bracket_content = match.group(1)
            # Handle empty list case
            if not bracket_content.strip():
                return [], False
            # Split by comma and clean up whitespace and quotes
            result_list = [
                item.strip().strip("'\"")
                for item in bracket_content.split(",")
                if item.strip()
            ]
            return result_list, False

    # No "Final Answer:" found anywhere
    return [], True


def _set_f1(truth: set[str], parsed: tuple[list[str], bool]) -> float:
    # Both a parse failure and a valid empty answer yield an empty node list.
    nodes, failed_to_parse = parsed
    if failed_to_parse:
        return 0.0
    predicted = set(nodes)
    if not predicted and not truth:
        return 1.0

    overlap = len(predicted & truth)
    if not overlap:
        return 0.0
    recall = overlap / len(truth)
    precision = overlap / len(predicted)
    return 2 * (recall * precision) / (recall + precision)


def process_results(doc, results):
    """
    Process results and compute set-based F1 scores.
    Returns both strict F1 (last line only) and flexible F1 (search all lines).

    Args:
        doc: Document containing ground truth answer_nodes
        results: List containing model generation

    Returns:
        Dictionary with f1 and flexible_f1 scores
    """
    response = results[0] if results and isinstance(results[0], str) else ""
    truth = set(doc["answer_nodes"])
    return {
        "f1": _set_f1(truth, extract_answer_list(response)),
        "flexible_f1": _set_f1(truth, extract_answer_list_flexible(response)),
    }
