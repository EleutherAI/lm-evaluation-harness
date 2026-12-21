from zipfile import ZipFile

import datasets
import pandas as pd
from huggingface_hub import hf_hub_download


def load_cmmlu(subject: str, **kwargs) -> dict[str, datasets.Dataset]:
    """Read one subject from the dataset's zip, as its Hub loading script did.

    `datasets` no longer runs loading scripts, and the Hub has no Parquet conversion.
    """
    path = hf_hub_download(
        repo_id="lmlmcat/cmmlu",
        repo_type="dataset",
        filename="cmmlu_v1_0_1.zip",
        revision="efcc940752ea4a1ea94d2727f11f83858d64fc8e",
    )
    columns = ["Question", "A", "B", "C", "D", "Answer"]
    features = datasets.Features({c: datasets.Value("string") for c in columns})
    with ZipFile(path) as archive:
        return {
            split: datasets.Dataset.from_list(
                pd.read_csv(
                    archive.open(f"{split}/{subject}.csv"), index_col=0
                ).to_dict(orient="records"),
                features=features,
            )
            for split in ("test", "dev")
        }
