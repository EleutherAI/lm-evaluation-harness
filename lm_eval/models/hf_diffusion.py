"""Diffusion language models evaluated through their own samplers.

Diffusion LMs (LLaDA, Dream, Nemotron-Labs-Diffusion, ...) ship ``trust_remote_code``
models whose ``generate`` is either missing or takes arguments incompatible with
``transformers.GenerationMixin``. ``DiffusionLM`` reuses everything from ``HFLM``
(loading, chat templates, tokenization, batching, stop strings) and replaces only
``_model_generate``: an adapter maps the HFLM call onto the model's native sampler and
the result is normalized back to ``prompt + continuation``.

Only ``generate_until`` is supported: masked diffusion models do not define a
left-to-right token likelihood.
"""

from __future__ import annotations

import inspect
import logging
import sys
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
import transformers
from packaging.version import parse as vparse

from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM
from lm_eval.models.utils_hf import stop_sequences_criteria


if TYPE_CHECKING:
    from collections.abc import Callable

eval_logger = logging.getLogger(__name__)

TRANSFORMERS_5 = vparse(transformers.__version__).major >= 5

ADAPTERS: dict[str, Callable] = {}

# config.model_type or config.architectures entry -> adapter
AUTO_ADAPTER = {
    "llada2_moe": "llada2",
    "gfusion": "gfusion",
    "nemotron_labs_diffusion": "nemotron_diff",
    "flung": "flung",
    "dream": "dream",
    "llada": "llada_v1",
    "lladamoe": "llada_v1",
    "fast_dllm_v2": "hf_like",
    "Fast_dLLM_Qwen": "hf_like",
}


def adapter(name: str) -> Callable[[Callable], Callable]:
    """Register ``fn(lm, context, attention_mask, max_new_tokens, gen_kwargs)``."""

    def wrap(fn: Callable) -> Callable:
        ADAPTERS[name] = fn
        return fn

    return wrap


def _round_up(n: int, m: int) -> int:
    return -(-n // m) * m


def _temperature(kw: dict) -> float:
    do_sample = kw.pop("do_sample", None)
    temp = float(kw.pop("temperature", 0.0) or 0.0)
    return 0.0 if do_sample is False else temp


_warned: set[tuple[str, ...]] = set()


def _accepted(fn: Callable, kw: dict) -> dict:
    """Drop kwargs the target sampler does not take (unless it has ``**kwargs``)."""
    params = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return kw
    dropped = tuple(sorted(set(kw) - set(params)))
    if dropped and dropped not in _warned:
        _warned.add(dropped)
        eval_logger.warning(
            "dllm: %s does not accept %s, ignored", fn.__qualname__, list(dropped)
        )
    return {k: v for k, v in kw.items() if k in params}


def _ids(out: Any) -> torch.Tensor:
    """Token ids from the various return types of remote ``generate`` methods."""
    if isinstance(out, tuple):  # (ids, nfe) and similar
        out = out[0]
    if isinstance(out, dict):
        for key in ("sequences", "reply_ids", "output_ids"):
            if key in out:
                out = out[key]
                break
    elif hasattr(out, "sequences"):
        out = out.sequences
    out = torch.as_tensor(out, dtype=torch.long)
    return out.unsqueeze(0) if out.dim() == 1 else out


@adapter("hf_like")
def gen_hf_like(lm, ctx, attn, max_new, kw):
    """Models whose ``generate`` follows the HF signature (Fast-dLLM v2, plain AR models)."""
    temp = _temperature(kw)
    if temp > 0:
        kw.update(do_sample=True, temperature=temp)
    else:
        kw.update(do_sample=False)
    kw.setdefault("pad_token_id", lm.tokenizer.pad_token_id)
    fn = lm.model.generate
    return fn(
        input_ids=ctx, attention_mask=attn, max_new_tokens=max_new, **_accepted(fn, kw)
    )


class _TailLogits:
    """``logits[b, lo:hi, ...]`` for positions inside the computed tail starting at ``offset``."""

    def __init__(self, logits: torch.Tensor, offset: int):
        self.logits, self.offset = logits, offset

    def __getitem__(self, idx):
        b, pos, *rest = idx
        if pos.start is None or pos.start < self.offset:
            raise IndexError(
                f"only positions >= {self.offset} were computed, asked for {pos}"
            )
        return self.logits[
            (b, slice(pos.start - self.offset, pos.stop - self.offset), *rest)
        ]


def _tail_logits_forward(model, block: int) -> Callable:
    """Compute LM-head logits only for the last ``block`` positions.

    LLaDA2 ``generate`` re-encodes prompt + answer at every step without a KV cache and
    reads only the logits of the current block; full float32 logits over a 50k-token
    prompt alone need ~32 GB.
    """
    forward = type(model).forward

    def tail_forward(input_ids, **kwargs):
        hook = model.lm_head.register_forward_pre_hook(
            lambda m, args: (args[0][:, -block:],)
        )
        try:
            out = forward(model, input_ids, **kwargs)
        finally:
            hook.remove()
        out.logits = _TailLogits(out.logits, input_ids.shape[1] - block)
        return out

    return tail_forward


@adapter("llada2")
def gen_llada2(lm, ctx, attn, max_new, kw):
    """InclusionAI LLaDA2.x (``llada2_moe``)."""
    block = int(kw.pop("block_length", 32))
    kw.setdefault("eos_early_stop", True)
    kw["temperature"] = _temperature(kw)
    fn = lm.model.generate
    lm.model.forward = _tail_logits_forward(lm.model, block)
    try:
        return fn(
            inputs=ctx,
            block_length=block,
            gen_length=_round_up(max_new, block),
            **_accepted(fn, kw),
        )
    finally:
        del lm.model.forward


@adapter("gfusion")
def gen_gfusion(lm, ctx, attn, max_new, kw):
    block = int(kw.pop("block_length", kw.pop("block_size", 32)))
    if "steps" in kw:
        kw["denoise_steps"] = kw.pop("steps")
    temp = _temperature(kw)
    kw.setdefault("eos_early_stop", True)
    fn = lm.model.generate
    return fn(
        input_ids=ctx,
        block_size=block,
        max_new_tokens=_round_up(max_new, block),
        do_sample=temp > 0,
        temperature=temp,
        **_accepted(fn, kw),
    )


@adapter("nemotron_diff")
def gen_nemotron_diff(lm, ctx, attn, max_new, kw):
    """NVIDIA Nemotron-Labs-Diffusion; ``mode=ar`` uses its autoregressive decoding."""
    block = int(kw.pop("block_length", 32))
    kw["temperature"] = _temperature(kw)
    kw.setdefault("eos_token_id", lm.eot_token_id)
    if kw.pop("mode", "diffusion") == "ar":
        # switches the attention layers to causal for the rest of the process
        fn = lm.model.ar_generate
        return fn(prompt_ids=ctx, max_new_tokens=max_new, **_accepted(fn, kw))
    threshold = kw.get("threshold", 0.9)
    kw["threshold"] = None if str(threshold).lower() == "none" else float(threshold)
    fn = lm.model.generate
    return fn(
        prompt_ids=ctx,
        max_new_tokens=_round_up(max_new, block),
        block_length=block,
        **_accepted(fn, kw),
    )


@adapter("flung")
def gen_flung(lm, ctx, attn, max_new, kw):
    temp = _temperature(kw)
    if temp > 0:
        kw["temperature"] = temp
    kw.setdefault("seed", 1234)
    end_id = lm.tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for row, mask in zip(ctx, attn, strict=True):
        out = lm.model.generate(
            row[mask.bool()], end_id=end_id, max_new_tokens=max_new, **kw
        )
        rows.append(_ids(out)[0].to(ctx.device))
    return rows


@adapter("dream")
def gen_dream(lm, ctx, attn, max_new, kw):
    """Dream-org Dream-v0 ``diffusion_generate``."""
    temp = _temperature(kw)
    kw.setdefault("steps", max_new)
    kw.setdefault("alg", "entropy")
    kw.setdefault("alg_temp", 0.0)
    kw.setdefault("top_p", 0.95 if temp > 0 else None)
    kw.setdefault("mask_token_id", lm.config.mask_token_id)  # null in generation_config
    return lm.model.diffusion_generate(
        ctx,
        # otherwise Dream builds one via GenerationConfig.from_model_config,
        # which fails on transformers 5
        generation_config=lm.model.generation_config,
        attention_mask=attn,
        max_new_tokens=max_new,
        temperature=temp,
        output_history=False,
        return_dict_in_generate=True,
        **kw,
    )


@torch.no_grad()
def llada_v1_generate(
    model,
    prompt: torch.Tensor,
    gen_length: int = 1024,
    block_length: int = 32,
    steps: int | None = None,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    mask_id: int = 126336,
    eos_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    """Low-confidence remasking sampler of ML-GSAI/LLaDA ``generate.py`` (batch 1).

    The LLaDA-8B and LLaDA-MoE checkpoints ship no sampler. ``steps`` defaults to
    ``gen_length`` (one token per step); blocks after the first EOS are skipped.
    """
    steps = steps or gen_length
    x = torch.full(
        (1, prompt.shape[1] + gen_length),
        mask_id,
        dtype=torch.long,
        device=prompt.device,
    )
    x[:, : prompt.shape[1]] = prompt
    prompt_index = x != mask_id
    num_blocks = gen_length // block_length
    steps_per_block = max(steps // num_blocks, 1)
    for b in range(num_blocks):
        lo = prompt.shape[1] + b * block_length
        hi = lo + block_length
        n_mask = (x[:, lo:hi] == mask_id).sum(dim=1, keepdim=True)
        base, rem = n_mask // steps_per_block, n_mask % steps_per_block
        schedule = base.repeat(1, steps_per_block)
        schedule[:, : int(rem)] += 1
        for i in range(steps_per_block):
            mask_index = x[:, lo:hi] == mask_id
            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                logits = model(torch.cat([x, un_x]), use_cache=False).logits[:, lo:hi]
                logits, un_logits = logits.chunk(2)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, use_cache=False).logits[:, lo:hi]
            logits = logits.float()
            if temperature > 0:
                noise = torch.rand_like(logits, dtype=torch.float64)
                logits = logits.double().exp() / (-torch.log(noise)) ** temperature
            x0 = logits.argmax(dim=-1)
            conf = torch.gather(
                F.softmax(logits.float(), dim=-1), -1, x0.unsqueeze(-1)
            ).squeeze(-1)
            conf = torch.where(
                mask_index, conf, torch.tensor(-float("inf"), device=x.device)
            )
            k = int(schedule[0, i])
            if k > 0:
                idx = torch.topk(conf[0], k=k).indices
                x[0, lo + idx] = x0[0, idx]
        if eos_ids and any((x[0, lo:hi] == e).any() for e in eos_ids):
            x = x[:, :hi]
            break
    return x


@adapter("llada_v1")
def gen_llada_v1(lm, ctx, attn, max_new, kw):
    block = int(kw.pop("block_length", 32))
    gen_length = _round_up(max_new, block)
    eos = {lm.eot_token_id}
    for tok in ("<|eot_id|>", "<|endoftext|>", "<|im_end|>", "<|role_end|>"):
        tid = lm.tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid != lm.tokenizer.unk_token_id:
            eos.add(tid)
    return llada_v1_generate(
        lm.model,
        ctx,
        gen_length=gen_length,
        block_length=block,
        steps=int(kw.pop("steps", gen_length)),
        temperature=_temperature(kw),
        cfg_scale=float(kw.pop("cfg_scale", 0.0)),
        mask_id=int(
            kw.pop("mask_id", None)
            or getattr(lm.config, "mask_token_id", None)
            or lm.tokenizer.mask_token_id  # LLaDA-MoE: <|mask|>, null in config
            or 126336
        ),
        eos_ids=tuple(eos),
    )


# --- transformers 5 compatibility for remote code written against transformers 4 ---


def _default_rope_parameters(config=None, device=None, seq_len=None, **kwargs):
    """Transformers 4 ``_compute_default_rope_parameters``, removed in transformers 5."""
    rope = getattr(config, "rope_parameters", None) or {}
    base = getattr(config, "rope_theta", None) or rope.get("rope_theta", 10000.0)
    partial = getattr(config, "partial_rotary_factor", None) or rope.get(
        "partial_rotary_factor", 1.0
    )
    head_dim = (
        getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial)
    exponent = torch.arange(0, dim, 2, dtype=torch.int64).to(
        device=device, dtype=torch.float
    )
    exponent = exponent / dim
    return 1.0 / (base**exponent), 1.0


def register_default_rope() -> None:
    """Remote rotary embeddings look up ``ROPE_INIT_FUNCTIONS["default"]``."""
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except ImportError:
        return
    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope_parameters)


def register_remote_weight_conversion(
    pretrained: str, auto_class: str, revision: str = "main"
) -> None:
    """Let transformers 5 convert per-expert checkpoints of remote models built on native classes.

    transformers skips its checkpoint conversions (e.g. ``experts.{i}.up_proj`` ->
    ``experts.gate_up_proj``) for custom-code models unless the class is registered
    explicitly; without it such MoE experts stay randomly initialized.
    """
    try:
        from transformers.conversion_mapping import (
            get_checkpoint_conversion_mapping,
            register_checkpoint_conversion_mapping,
        )
    except ImportError:
        return
    config = transformers.AutoConfig.from_pretrained(
        pretrained, revision=revision, trust_remote_code=True
    )
    target = (getattr(config, "auto_map", None) or {}).get(auto_class)
    mapping = get_checkpoint_conversion_mapping(getattr(config, "model_type", None))
    if not target or not mapping:
        return
    class_name = target.split(".")[-1]
    register_checkpoint_conversion_mapping(class_name, mapping, overwrite=True)
    eval_logger.warning(
        "dllm: weight conversion of model_type=%s registered for %s",
        config.model_type,
        class_name,
    )


def _drop_new_kwargs(cls: type, name: str) -> None:
    """Let an override with a transformers 4 signature ignore kwargs added in transformers 5."""
    method = vars(cls).get(name)
    if method is None or any(
        p.kind is p.VAR_KEYWORD for p in inspect.signature(method).parameters.values()
    ):
        return
    setattr(cls, name, lambda self, *args, _orig=method, **kwargs: _orig(self, *args))
    eval_logger.warning(
        "dllm: %s.%s patched to ignore new transformers 5 kwargs", cls.__name__, name
    )


def patch_remote_code(pretrained: str, auto_class: str, revision: str = "main") -> None:
    """Fix transformers 4 remote code that breaks on transformers 5 in ways fixable from outside.

    - ``GenerationConfig`` subclasses overriding ``validate(self, is_init=False)``:
      transformers 5 calls it with ``user_set_attributes=`` (Dream-v0).
    - model ``__init__`` without ``self.post_init()``: transformers 5 sets
      ``all_tied_weights_keys`` there and loading fails without it (LLaDA-8B);
      ``tie_weights(self)`` then gets ``recompute_mapping=``.

    Remote modules are cached per file hash, so classes are patched in place.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = transformers.AutoConfig.from_pretrained(
        pretrained, revision=revision, trust_remote_code=True
    )
    target = (getattr(config, "auto_map", None) or {}).get(auto_class)
    if not target:
        return
    model_cls = get_class_from_dynamic_module(target, pretrained, revision=revision)
    init_src = (
        inspect.getsource(model_cls.__init__) if "__init__" in vars(model_cls) else ""
    )
    if (
        init_src
        and "post_init" not in init_src
        and not getattr(model_cls, "_dllm_post_init", False)
    ):
        original_init = model_cls.__init__

        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            # skip for subclasses (e.g. the GenerationMixin wrapper transformers adds)
            if type(self).__init__ is __init__:
                self.post_init()

        model_cls.__init__ = __init__
        model_cls._dllm_post_init = True
        eval_logger.warning(
            "dllm: %s.__init__ patched to call post_init()", model_cls.__name__
        )
    _drop_new_kwargs(model_cls, "tie_weights")
    for obj in vars(sys.modules[model_cls.__module__]).values():
        if isinstance(obj, type) and issubclass(obj, transformers.GenerationConfig):
            _drop_new_kwargs(obj, "validate")


@torch.no_grad()
def reinit_rope_buffers(model: torch.nn.Module) -> int:
    """Recompute ``inv_freq`` of remote rotary embeddings; returns the number of fixed modules.

    transformers 5 builds models on the meta device and restores only persistent
    weights, so non-persistent buffers computed in a remote module's ``__init__`` stay
    uninitialized memory (Dream-v0: ``inv_freq`` ~1e29).
    """
    fixed = 0
    for module in model.modules():
        inv = getattr(module, "inv_freq", None)
        if not isinstance(inv, torch.Tensor):
            continue
        if (
            callable(getattr(module, "rope_init_fn", None))
            and getattr(module, "config", None) is not None
        ):
            new, scaling = module.rope_init_fn(
                module.config, inv.device, **getattr(module, "rope_kwargs", {})
            )
            if hasattr(module, "attention_scaling"):
                module.attention_scaling = scaling
        elif hasattr(module, "base") and hasattr(module, "dim"):
            exponent = torch.arange(0, module.dim, 2, device=inv.device).float()
            new = 1.0 / (module.base ** (exponent / module.dim))
        else:
            continue
        new = new.to(device=inv.device, dtype=inv.dtype)
        if new.shape == inv.shape and not torch.allclose(new, inv):
            inv.copy_(new)
            if isinstance(getattr(module, "original_inv_freq", None), torch.Tensor):
                module.original_inv_freq = new.clone()
            fixed += 1
    if fixed:
        eval_logger.warning(
            "dllm: recomputed uninitialized rotary inv_freq in %d modules", fixed
        )
    return fixed


def resolve_adapter(name: str, config: Any) -> str:
    """Validate ``name``; for ``"auto"`` pick by ``model_type``, then ``architectures``."""
    if name == "auto":
        keys = [
            getattr(config, "model_type", None),
            *(getattr(config, "architectures", None) or []),
        ]
        name = next((AUTO_ADAPTER[k] for k in keys if k in AUTO_ADAPTER), "hf_like")
    if name not in ADAPTERS:
        raise ValueError(f"unknown adapter {name!r}; known: {sorted(ADAPTERS)}")
    return name


@register_model("dllm", "hf-diffusion")
class DiffusionLM(HFLM):
    """``HFLM`` whose generation goes through a diffusion LM's native sampler.

    Sampler options (``steps``, ``block_length``, ``threshold``, ``cfg_scale``, ...)
    are passed through ``--gen_kwargs``; unknown ones are dropped with a warning.
    """

    def __init__(
        self,
        pretrained: str | transformers.PreTrainedModel,
        adapter: str = "auto",
        auto_class: str | None = None,
        convert_weights: bool = True,
        strip_leading_newlines: bool = False,
        **kwargs,
    ) -> None:
        r"""Initialize a DiffusionLM.

        Args:
            pretrained: Hub id, local path or a loaded model, as for ``HFLM``.
            adapter: One of ``ADAPTERS`` or ``"auto"`` to pick it from
                ``config.model_type`` / ``config.architectures`` (``AUTO_ADAPTER``),
                falling back to ``"hf_like"``.
            auto_class: ``transformers`` auto class to load the model with, e.g.
                ``"AutoModel"`` for checkpoints that register no causal-LM class.
                Defaults to ``AutoModelForCausalLM``.
            convert_weights: With transformers 5 and ``trust_remote_code``, register
                the native checkpoint conversion for remote MoE classes.
            strip_leading_newlines: Drop leading whitespace-only tokens of the answer
                before stop strings are applied. Some models start the answer with
                ``"\n\n"``, which ``until=["\n\n"]`` would cut to ``""``.
            **kwargs: Passed to ``HFLM``.
        """
        self.strip_leading_newlines = strip_leading_newlines
        if auto_class:
            self.AUTO_MODEL_CLASS = getattr(transformers, auto_class)
        remote = (
            TRANSFORMERS_5
            and bool(kwargs.get("trust_remote_code"))
            and isinstance(pretrained, str)
        )
        if remote:
            load_class = auto_class or "AutoModelForCausalLM"
            revision = kwargs.get("revision") or "main"
            register_default_rope()
            if convert_weights:
                register_remote_weight_conversion(pretrained, load_class, revision)
            patch_remote_code(pretrained, load_class, revision)
        kwargs.setdefault("backend", "causal")
        super().__init__(pretrained=pretrained, **kwargs)
        if remote:
            reinit_rope_buffers(self.model)
        self.adapter_name = adapter = resolve_adapter(adapter, self.config)
        eval_logger.info(
            "dllm: adapter=%s, model class=%s", adapter, type(self.model).__name__
        )

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError(
            "dllm supports generate_until tasks only: diffusion LMs do not define "
            "a left-to-right token likelihood."
        )

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError(
            "dllm supports generate_until tasks only: diffusion LMs do not define "
            "a left-to-right token likelihood."
        )

    def _model_generate(
        self,
        context: torch.Tensor,
        max_length: int,
        stop: list[str],
        **generation_kwargs,
    ) -> torch.Tensor:
        attn = generation_kwargs.pop("attention_mask", None)
        if attn is None:
            attn = torch.ones_like(context)
        for key in ("pad_token_id", "use_cache", "stopping_criteria"):
            generation_kwargs.pop(key, None)
        if self.adapter_name == "hf_like":
            # as in HFLM: stop at the first stop sequence, special tokens included
            generation_kwargs["stopping_criteria"] = stop_sequences_criteria(
                self.tokenizer, stop, context.shape[1], context.shape[0]
            )
        elif context.shape[0] != 1:
            raise ValueError(
                f"dllm adapter {self.adapter_name!r} supports batch_size=1 only"
            )
        max_new = max_length - context.shape[1]
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.mixed_precision_dtype,
            enabled=self.mixed_precision_dtype is not None,
        ):
            out = ADAPTERS[self.adapter_name](
                self, context, attn, max_new, dict(generation_kwargs)
            )
        return self._with_prompt(context, out)

    def _with_prompt(self, context: torch.Tensor, out: Any) -> torch.Tensor:
        """Return ``[batch, prompt + continuation]``, whichever of the two the sampler returned."""
        rows = out if isinstance(out, list) else list(_ids(out))
        plen = context.shape[1]
        pad = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.eot_token_id
        )
        full = []
        for ctx_row, row in zip(context, rows, strict=True):
            row = row.to(context.device)
            if not (row.shape[0] >= plen and torch.equal(row[:plen], ctx_row)):
                row = torch.cat([ctx_row, row])
            if self.strip_leading_newlines:
                cont = row[plen:].tolist()
                while cont and not self.tokenizer.decode(cont[:1]).strip():
                    cont.pop(0)
                row = torch.cat(
                    [row[:plen], torch.tensor(cont, dtype=row.dtype, device=row.device)]
                )
            full.append(row)
        width = max(r.shape[0] for r in full)
        return torch.stack([F.pad(r, (0, width - r.shape[0]), value=pad) for r in full])
