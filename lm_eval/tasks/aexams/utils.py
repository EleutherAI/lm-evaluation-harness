import datasets


# OALL/Arabic_EXAMS keeps all five subjects in one config; each task keeps its own.
def _subject(dataset: datasets.Dataset, subject: str) -> datasets.Dataset:
    return dataset.filter(lambda doc: doc["subject"] == subject)


def process_biology(dataset: datasets.Dataset) -> datasets.Dataset:
    return _subject(dataset, "الأحياء")


def process_islamic_studies(dataset: datasets.Dataset) -> datasets.Dataset:
    return _subject(dataset, "الدراسات الإسلامية")


def process_physics(dataset: datasets.Dataset) -> datasets.Dataset:
    return _subject(dataset, "الفيزياء")


def process_science(dataset: datasets.Dataset) -> datasets.Dataset:
    return _subject(dataset, "العلوم")


def process_social(dataset: datasets.Dataset) -> datasets.Dataset:
    return _subject(dataset, "الاجتماعيات")
