# Diffusion Language Models (`dllm`)

`--model dllm` (alias `hf-diffusion`) evaluates diffusion language models such as LLaDA, Dream or Nemotron-Labs-Diffusion through their own samplers.

These models are distributed as `trust_remote_code` Hugging Face checkpoints, but their generation does not go through `transformers.GenerationMixin.generate`: they decode blocks of masked tokens over several denoising steps, and each model family ships its own sampler with its own arguments (`gen_length`, `block_length`, `steps`, `threshold`, ...). `--model hf` therefore either fails or silently produces autoregressive output from a model that was never trained for it.

`DiffusionLM` subclasses `HFLM` and only replaces `_model_generate`. Model loading, chat templates, tokenization, truncation, stop sequences and answer post-processing stay exactly as in `--model hf`. An *adapter* translates the HFLM generation call (prompt ids, number of new tokens, `gen_kwargs`) into a call of the model's native sampler and normalizes its output back to `prompt + continuation`.

## Limitations

- Only `generate_until` tasks are supported. Masked diffusion models do not define a left-to-right token likelihood, so `loglikelihood` and `loglikelihood_rolling` raise `NotImplementedError`.
- `batch_size=1` for every adapter except `hf_like`.
- Many samplers have no KV cache and re-encode the whole prompt and answer at every denoising step. Expect tasks with long prompts to be much slower than with autoregressive models of the same size.

## Usage

```bash
pip install "lm_eval[hf]"

lm_eval --model dllm \
    --model_args pretrained=inclusionAI/LLaDA2.2-mini,dtype=bfloat16,trust_remote_code=True \
    --tasks gsm8k \
    --apply_chat_template \
    --gen_kwargs max_gen_toks=512 \
    --batch_size 1
```

From Python:

```python
import lm_eval

results = lm_eval.simple_evaluate(
    model="dllm",
    model_args="pretrained=nvidia/Nemotron-Labs-Diffusion-3B,dtype=bfloat16,trust_remote_code=True,auto_class=AutoModel",
    tasks=["gsm8k"],
    gen_kwargs="max_gen_toks=512",
    apply_chat_template=True,
    batch_size=1,
)
```

## Model arguments

All `hf` model arguments are accepted. In addition:

| Argument                 | Default                | Description                                                                                                                                                                                      |
|--------------------------|------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `adapter`                | `auto`                 | Sampler adapter (see below). `auto` picks it from `config.model_type`, then `config.architectures`, and falls back to `hf_like`.                                                                |
| `auto_class`             | `AutoModelForCausalLM` | `transformers` auto class used to load the checkpoint, e.g. `AutoModel` for checkpoints that register no causal-LM class.                                                                     |
| `convert_weights`        | `True`                 | With `transformers>=5` and `trust_remote_code=True`, register the native checkpoint conversion (per-expert to fused MoE weights) for remote classes built on native ones.                        |
| `strip_leading_newlines` | `False`                | Drop whitespace-only tokens at the start of the answer before stop sequences are applied. Needed for models that begin the answer with `"\n\n"`, which `until: ["\n\n"]` would cut to an empty string. |

## Adapters and tested models

Sampler options are passed through `--gen_kwargs` together with `max_gen_toks`. Options the sampler does not accept are dropped with a warning. Decoding is greedy (`temperature=0`) unless `temperature` / `do_sample` say otherwise.

| Adapter         | Models                                                                       | Extra `--model_args`                      | Sampler `--gen_kwargs` (default)                                                                         |
|-----------------|------------------------------------------------------------------------------|-------------------------------------------|----------------------------------------------------------------------------------------------------------|
| `llada2`        | `inclusionAI/LLaDA2.2-mini`                                                  |                                           | `block_length` (32), `temperature`, other arguments of the model's `generate` (`eos_early_stop=True`)    |
| `gfusion`       | `ai-sage/GFusion-10B-A1.8B-bf16`                                             | `experts_implementation=batched_mm`       | `block_length` (32), `steps` (mapped to `denoise_steps`), `temperature`                                  |
| `nemotron_diff` | `nvidia/Nemotron-Labs-Diffusion-3B`, `nvidia/Nemotron-Labs-Diffusion-8B`     | `auto_class=AutoModel`                    | `block_length` (32), `threshold` (0.9; `None` for top-k without threshold), `mode=ar` for `ar_generate` |
| `flung`         | `black-forest-labs/flung-8b`                                                 | `auto_class=AutoModel,max_length=16384`   | `steps`, `stable_stop`, `temperature`, `top_p` (model config), `seed` (1234)                             |
| `dream`         | `Dream-org/Dream-v0-Instruct-7B`                                             | `auto_class=AutoModel`                    | `steps` (`max_gen_toks`), `alg` (`entropy`), `alg_temp` (0), `top_p`                                     |
| `llada_v1`      | `GSAI-ML/LLaDA-8B-Instruct`, `inclusionAI/LLaDA-MoE-7B-A1B-Instruct`         | `max_length=4096` for LLaDA-8B            | `block_length` (32), `steps` (answer length), `cfg_scale` (0), `mask_id`                                 |
| `hf_like`       | `Dream-org/DreamReasoner-8B`, Fast-dLLM v2, any autoregressive HF model      |                                           | same as `model.generate`                                                                                 |

LLaDA-8B and LLaDA-MoE ship no sampler in their repositories; `llada_v1` is the low-confidence remasking sampler from [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA). Blocks after the first EOS are skipped.

For `llada2`, LM-head logits are computed only for the block being denoised. The model's `generate` reads nothing else, and full float32 logits over a 50k-token prompt alone take about 32 GB.

## transformers 5

Much of the remote code of these models was written against `transformers` 4. When `transformers>=5` and `trust_remote_code=True`, `dllm` applies a few narrowly scoped fixes before and after loading. With `transformers` 4 none of them is applied.

- Register the `"default"` entry of `ROPE_INIT_FUNCTIONS` used by remote rotary embeddings.
- Call `post_init()` for remote models whose `__init__` does not (LLaDA-8B), and let `tie_weights` / `GenerationConfig.validate` overrides ignore keyword arguments added in `transformers` 5 (Dream-v0).
- Recompute non-persistent rotary `inv_freq` buffers that stay uninitialized after meta-device loading (Dream-v0).
- Register checkpoint weight conversions for remote MoE classes built on native ones (`convert_weights`).

## Adding a model

An adapter is a function `fn(lm, context, attention_mask, max_new_tokens, gen_kwargs)` registered with `@adapter("name")` in `lm_eval/models/hf_diffusion.py`. It may return token ids with or without the prompt, as a tensor, a list of rows, a tuple whose first element is the ids, or a dict / `ModelOutput` with `sequences`. Add the model's `model_type` or architecture to `AUTO_ADAPTER` to make `adapter=auto` pick it.
