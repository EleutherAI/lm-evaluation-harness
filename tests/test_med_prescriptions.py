import random

import datasets

from lm_eval.tasks.med_prescriptions import utils


def _sample_dataset():
    return datasets.Dataset.from_list(
        [
            {
                "results": repr(
                    {
                        "procedure": {
                            "chief_complaints_diagnosis": "Acute viral fever with headache",
                        },
                        "medicine_details": [
                            {
                                "medicine_name": "Paracetamol 500mg",
                                "medicine_frequency": "bd",
                                "course_duration": "5 days",
                            },
                            {
                                "medicine_name": "Cetirizine 10mg",
                                "medicine_frequency": "od",
                                "course_duration": "3 days",
                            },
                            {
                                "medicine_name": "Pantoprazole 40mg",
                                "medicine_frequency": "od",
                                "course_duration": "7 days",
                            },
                        ],
                    }
                )
            },
            {
                # Invalid row (missing diagnosis & medicines) should be filtered out cleanly.
                "results": repr({"procedure": {}, "medicine_details": []})
            },
        ]
    )


def test_med_prescriptions_choices_deterministic_and_match_prompt():
    random.seed(42)
    processed = utils.process_docs(_sample_dataset())
    assert len(processed) == 1
    doc = processed[0]

    for text_fn, choice_fn in [
        (utils.doc_to_text_easy, utils.doc_to_choice_easy),
        (utils.doc_to_text_hard, utils.doc_to_choice_hard),
    ]:
        prompt = text_fn(doc)
        choices_1 = choice_fn(doc)
        choices_2 = choice_fn(doc)

        assert len(choices_1) == 4
        assert choices_1 == choices_2
        assert choices_1[utils.doc_to_target(doc)] == doc["gold"]
        for label, choice in zip(["A", "B", "C", "D"], choices_1, strict=True):
            assert f"{label}. {choice}" in prompt
