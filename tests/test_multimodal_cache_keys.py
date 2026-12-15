"""Regression tests for multimodal cache keys (hash_args).

`--use_cache` crashed before inference whenever a task request carried a PIL
image or byte-like payload, because `hash_args()` fed the request arguments
straight into `json.dumps()`. The fix replaces such payloads with type-tagged
content digests via a JSON `default` handler.
"""

import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from lm_eval.api.instance import Instance
from lm_eval.api.model import CachingLM, hash_args


def _img(color, size=(2, 2)):
    return Image.new("RGB", size, color)


def test_image_request_produces_stable_key():
    key1 = hash_args("generate_until", ("prompt", {}, {"visual": [_img((255, 0, 0))]}))
    key2 = hash_args("generate_until", ("prompt", {}, {"visual": [_img((255, 0, 0))]}))
    assert key1 == key2


def test_identical_content_same_key_across_instances():
    # separate image objects with identical content share one cache entry
    a = hash_args("generate_until", ({"visual": [_img((10, 20, 30))]},))
    b = hash_args("generate_until", ({"visual": [_img((10, 20, 30))]},))
    assert a == b


def test_different_content_different_keys():
    red = hash_args("generate_until", ({"visual": [_img((255, 0, 0))]},))
    blue = hash_args("generate_until", ({"visual": [_img((0, 0, 255))]},))
    assert red != blue


def test_bytes_payloads_hash_content():
    k = hash_args("generate_until", ({"audio": [b"payload"]},))
    assert k == hash_args("generate_until", ({"audio": [b"payload"]},))
    assert k != hash_args("generate_until", ({"audio": [b"other"]},))


def test_bytearray_matches_equivalent_bytes():
    assert hash_args("generate_until", ([b"xyz"],)) == hash_args(
        "generate_until", ([bytearray(b"xyz")],)
    )


def test_audio_waveform_cache_key_depends_on_samples_shape_and_dtype():
    def key(waveform):
        audio = {"array": waveform, "sampling_rate": 16000}
        return hash_args("generate_until", ("<audio>", {}, {"audio": [audio]}))

    samples = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert key(samples) == key(np.asfortranarray(samples))
    assert key(samples) != key(samples + 1)
    assert key(samples) != key(samples.reshape(3, 2))
    assert key(samples) != key(samples.view(np.int32))


def test_object_arrays_are_not_cacheable():
    with pytest.raises(TypeError, match="ndarray"):
        hash_args("generate_until", (np.array([object()], dtype=object),))


@pytest.mark.parametrize("mask", [[False, True], [True, False]])
def test_masked_arrays_are_not_cacheable(mask):
    masked_samples = np.ma.array([0.0, 0.1], mask=mask)
    with pytest.raises(TypeError, match="MaskedArray"):
        hash_args("generate_until", (masked_samples,))


def test_audio_request_reuses_persisted_response(tmp_path):
    def request(samples):
        audio = {"array": np.array(samples, dtype=np.float32), "sampling_rate": 16000}
        return Instance("generate_until", {}, ("<audio>", {}, {"audio": [audio]}), 0)

    model = Mock()
    model.generate_until.side_effect = [["first"], ["second"]]
    cache_file = str(tmp_path / "responses.sqlite")
    cache = CachingLM(model, cache_file)
    try:
        assert cache.generate_until([request([0.0, 0.1])]) == ["first"]
    finally:
        cache.dbdict.close()

    reopened = CachingLM(model, cache_file)
    try:
        assert reopened.generate_until([request([0.0, 0.1])]) == ["first"]
        assert reopened.generate_until([request([0.0, 0.2])]) == ["second"]
    finally:
        reopened.dbdict.close()
    assert model.generate_until.call_count == 2


def test_text_only_keys_remain_compatible():
    req = ("prompt", {"until": ["\n"]}, {})
    expected = hashlib.sha256(
        json.dumps(["generate_until"] + list(req)).encode("utf-8")
    ).hexdigest()
    assert hash_args("generate_until", req) == expected


def test_unsupported_types_still_fail_loudly():
    class Opaque:
        pass

    with pytest.raises(TypeError):
        hash_args("generate_until", ({"obj": Opaque()},))
