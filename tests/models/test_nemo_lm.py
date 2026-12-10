import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from filelock import FileLock

from lm_eval.models import nemo_lm


@pytest.fixture
def fake_nemo(monkeypatch, tmp_path):
    model_module = ModuleType(
        "nemo.collections.nlp.models.language_modeling.megatron_gpt_model"
    )
    connector_module = ModuleType("nemo.collections.nlp.parts.nlp_overrides")
    locks = []

    def make_lock(path):
        lock = FileLock(path)
        locks.append(lock)
        return lock

    class TokenizerBuilder:
        def _build_tokenizer(self):
            assert locks[-1].is_locked
            self.tokenizer_ready = True

    class FakeModel(TokenizerBuilder):
        @classmethod
        def restore_from(cls, restore_path, **kwargs):
            model = cls()
            model._build_tokenizer()
            if Path(restore_path).name == "broken.nemo":
                raise RuntimeError("checkpoint restore failed")
            return model

        def freeze(self):
            pass

    class FakeConnector:
        def restore_from(self, *args, **kwargs):
            return SimpleNamespace(target=f"{model_module.__name__}.MegatronGPTModel")

    model_module.MegatronGPTModel = FakeModel
    connector_module.NLPSaveRestoreConnector = FakeConnector
    monkeypatch.setitem(sys.modules, model_module.__name__, model_module)
    monkeypatch.setitem(sys.modules, connector_module.__name__, connector_module)
    monkeypatch.setattr(
        nemo_lm, "_patch_pretrained_cfg", lambda config, trainer, **kwargs: config
    )
    monkeypatch.setattr(nemo_lm, "filelock", SimpleNamespace(FileLock=make_lock))
    monkeypatch.setattr(
        nemo_lm, "tempfile", SimpleNamespace(gettempdir=lambda: str(tmp_path))
    )
    return FakeModel, locks


def test_load_model_twice_restores_tokenizer_builder(fake_nemo, tmp_path, monkeypatch):
    model_class, locks = fake_nemo
    original_builder = model_class._build_tokenizer
    monkeypatch.setattr(model_class, "_build_tokenizer", original_builder)
    trainer = SimpleNamespace(local_rank=0)

    first = nemo_lm.load_model(str(tmp_path / "first.nemo"), trainer, 1, 1)
    second = nemo_lm.load_model(str(tmp_path / "second.nemo"), trainer, 1, 1)

    assert first.tokenizer_ready and second.tokenizer_ready
    assert model_class.__dict__["_build_tokenizer"] is original_builder
    assert [Path(lock.lock_file).name for lock in locks] == [
        "first.nemo.tokenizer.lock",
        "second.nemo.tokenizer.lock",
    ]
    assert all(not lock.is_locked for lock in locks)


def test_load_model_restores_inherited_builder_after_error(fake_nemo, tmp_path):
    model_class, locks = fake_nemo
    original_builder = model_class._build_tokenizer
    trainer = SimpleNamespace(local_rank=0)

    with pytest.raises(RuntimeError, match="checkpoint restore failed"):
        nemo_lm.load_model(str(tmp_path / "broken.nemo"), trainer, 1, 1)

    assert "_build_tokenizer" not in vars(model_class)
    assert model_class._build_tokenizer is original_builder
    assert not locks[0].is_locked
    retried = nemo_lm.load_model(str(tmp_path / "retry.nemo"), trainer, 1, 1)
    assert retried.tokenizer_ready
