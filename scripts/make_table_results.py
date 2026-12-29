"""Generate README tables under ../results/ by running this script from scripts/."""

import json
import logging
import os

from pytablewriter import LatexTableWriter, MarkdownTableWriter


logger = logging.getLogger(__name__)


def make_table(result_dict):
    """Generate table of results."""
    # Current results use "metric,filter" keys and may include non-numeric
    # metadata. Let the CLI handle both the task and group rows.
    if any("," in key for row in result_dict["results"].values() for key in row):
        from lm_eval.utils import make_table as make_cli_table

        tables = [make_cli_table(result_dict)]
        if result_dict.get("groups"):
            tables.append(make_cli_table(result_dict, "groups"))
        return "\n\n".join(tables)

    # Keep percentage scaling for legacy files with unqualified metric names.
    md_writer = MarkdownTableWriter()
    latex_writer = LatexTableWriter()
    md_writer.headers = ["Task", "Version", "Metric", "Value", "", "Stderr"]
    latex_writer.headers = ["Task", "Version", "Metric", "Value", "", "Stderr"]

    values = []

    for k, dic in sorted(result_dict["results"].items()):
        version = result_dict["versions"][k]
        percent = k == "squad2"
        for m, v in dic.items():
            if m.endswith("_stderr"):
                continue

            scale = 1 if percent or m == "ppl" else 100
            value = f"{v * scale:.2f}"
            if m + "_stderr" in dic:
                se = dic[m + "_stderr"] * scale
                values.append([k, version, m, value, "±", f"{se:.2f}"])
            else:
                values.append([k, version, m, value, "", ""])
            k = ""
            version = ""
    md_writer.value_matrix = values
    latex_writer.value_matrix = values

    # todo: make latex table look good
    # print(latex_writer.dumps())

    return md_writer.dumps()


if __name__ == "__main__":
    # loop dirs and subdirs in results dir
    # for each dir, load json files
    for dirpath, _, filenames in os.walk("../results"):
        # skip dirs without files
        if not filenames:
            continue
        path_readme = os.path.join(dirpath, "README.md")
        with open(path_readme, "w", encoding="utf-8") as f:
            # get path name, only last folder
            path_name = dirpath.split("/")[-1]
            f.write(f"# {path_name} \n\n")
        for filename in sorted([f for f in filenames if f.endswith(".json")]):
            path = os.path.join(dirpath, filename)
            with open(path, encoding="utf-8") as f:
                result_dict = json.load(f)
            with open(path_readme, "a", encoding="utf-8") as f:
                f.write(f"## {filename} \n")
                f.write(f"{make_table(result_dict)} \n")
