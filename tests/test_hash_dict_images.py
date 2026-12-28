import hashlib
import sys
from io import BytesIO

import pytest

from lm_eval.utils import hash_dict_images


def _byte_digest(payload):
    return hashlib.sha256(str(payload).encode()).hexdigest()


@pytest.mark.parametrize("payload", [b"sample bytes", bytearray(b"sample bytes")])
def test_hash_binary_payload_without_pillow(monkeypatch, payload):
    # Simulate an installation without the optional Pillow dependency.
    monkeypatch.setitem(sys.modules, "PIL", None)
    data = {"samples": [{"argument": payload}, (payload, "unchanged")]}

    result = hash_dict_images(data)

    digest = _byte_digest(payload)
    assert result == {"samples": [{"argument": digest}, (digest, "unchanged")]}
    assert data["samples"][0]["argument"] is payload
    assert result is not data
    assert result["samples"] is not data["samples"]


def test_copy_plain_nested_data_without_pillow(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    data = {"samples": [{"text": "answer", "score": 1}]}

    result = hash_dict_images(data)
    result["samples"][0]["score"] = 0

    assert data["samples"][0]["score"] == 1


def test_hash_binary_and_image_payloads_with_pillow():
    image_module = pytest.importorskip("PIL.Image")
    image = image_module.new("RGB", (2, 2), color="red")
    png = BytesIO()
    image.save(png, format="PNG")
    payload = b"binary argument"
    data = {"samples": [{"image": image, "payload": payload, "id": 1}]}

    assert hash_dict_images(data) == {
        "samples": [
            {
                "image": hashlib.sha256(png.getvalue()).hexdigest(),
                "payload": _byte_digest(payload),
                "id": 1,
            }
        ]
    }
    assert data["samples"][0]["image"] is image


def test_hash_dict_images_rejects_non_dictionary(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(TypeError, match="Input must be a dictionary"):
        hash_dict_images([b"sample bytes"])
