import pytest

from lm_eval.tasks.copal_id import utils as copal_id
from lm_eval.tasks.xcopa import utils as xcopa


@pytest.mark.parametrize(
    "doc_to_text, premise, expected",
    [
        # no period: every character is kept
        (xcopa.doc_to_text_th, "ปลวกกินบ้าน", "ปลวกกินบ้าน เพราะ"),
        (
            xcopa.doc_to_text_ta,
            "நான் என் சட்டைப்பையைக் காலி செய்தேன்",
            "நான் என் சட்டைப்பையைக் காலி செய்தேன் காரணமாக",
        ),
        (
            copal_id.doc_to_text_id,
            "Cowok itu mangku tasnya pas lagi naek angkot",
            "Cowok itu mangku tasnya pas lagi naek angkot karena",
        ),
        # a period is dropped
        (
            xcopa.doc_to_text_it,
            "L'oggetto era avvolto.",
            "L'oggetto era avvolto perché",
        ),
        (xcopa.doc_to_text_zh, "我掏空了口袋。", "我掏空了口袋 因为"),
        (copal_id.doc_to_text_id, "Kulitnya gatal. ", "Kulitnya gatal karena"),
    ],
)
def test_copa_premise_loses_only_its_period(doc_to_text, premise, expected):
    assert doc_to_text({"premise": premise, "question": "cause"}) == expected
