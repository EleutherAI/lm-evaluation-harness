import re
from pathlib import Path

import datasets


def load_wikitext(data_file, cache_dir=None, **metadata):
    """Load the original WikiText-35 splits without executing a Hub script."""
    data_dir = Path(datasets.DownloadManager().download_and_extract(data_file))
    # The original script yields each line, including blank lines and newlines.
    # Extract first: datasets 4.0 cannot resolve chained zip:// data_files URLs.
    return datasets.load_dataset(
        "text",
        data_files={
            "train": str(data_dir / "wiki.train.tokens"),
            "validation": str(data_dir / "wiki.valid.tokens"),
            "test": str(data_dir / "wiki.test.tokens"),
        },
        sample_by="line",
        keep_linebreaks=True,
        cache_dir=cache_dir,
    ).rename_column("text", "paragraph")


def wikitext_detokenizer(doc):
    string = doc["paragraph"]
    # contractions
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    # number separators
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    # punctuation
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    # double brackets
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    # miscellaneous
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")

    return string


def process_results(doc, results):
    (loglikelihood,) = results
    # IMPORTANT: wikitext counts number of words in *original doc before detokenization*
    _words = len(re.split(r"\s+", doc["paragraph"]))
    _bytes = len(doc["paragraph"].encode("utf-8"))
    return {
        "word_perplexity": (loglikelihood, _words),
        "byte_perplexity": (loglikelihood, _bytes),
        "bits_per_byte": (loglikelihood, _bytes),
    }
