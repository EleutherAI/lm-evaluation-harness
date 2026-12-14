import datasets
from huggingface_hub import hf_hub_download

from lm_eval.api.task import ConfigurableTask


# The official refs/convert/parquet export of facebook/mlqa.
PARQUET_REVISION = "0d43d0f635e3d5768fcc252c97bf59cff847859e"


class MLQA(ConfigurableTask):
    def __init__(self, config):
        config = dict(config)
        config.pop("class", None)
        super().__init__(config=config)

    def download(self, dataset_kwargs=None, **kwargs):
        if self.DATASET_PATH != "facebook/mlqa" or self.config.custom_dataset:
            return super().download(dataset_kwargs, **kwargs)

        options = dict(dataset_kwargs or {})
        revision = options.pop("revision", PARQUET_REVISION)
        options.pop("trust_remote_code", None)
        if options.get("data_files") is None and options.get("data_dir") is None:
            download = options.get("download_config") or datasets.DownloadConfig()
            # Warm Hub snapshots can be resolved offline by exact revision and
            # filename. Datasets cannot reliably recover data_dir-based cache keys.
            options["data_files"] = {
                split: hf_hub_download(
                    self.DATASET_PATH,
                    f"{self.DATASET_NAME}/{split}/0000.parquet",
                    repo_type="dataset",
                    revision=revision,
                    token=options.get("token", download.token),
                    cache_dir=download.cache_dir,
                    user_agent=download.user_agent,
                    local_files_only=download.local_files_only
                    or datasets.config.HF_DATASETS_OFFLINE,
                    force_download=download.force_download
                    or options.get("download_mode")
                    == datasets.DownloadMode.FORCE_REDOWNLOAD,
                    **({"proxies": download.proxies} if download.proxies else {}),
                )
                for split in ("test", "validation")
            }
        self.dataset = datasets.load_dataset(
            "parquet", name=self.DATASET_NAME, **options
        )
