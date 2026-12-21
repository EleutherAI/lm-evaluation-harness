"""AI/ML API chat-completions backend for lm-evaluation-harness.

AI/ML API (https://aimlapi.com) serves many hosted chat models through one
OpenAI-compatible endpoint. Set ``AIMLAPI_API_KEY`` and pass a model id from
https://api.aimlapi.com/v1/models (entries with ``type`` ``openai/chat-completions``).

Usage::

    export AIMLAPI_API_KEY=...
    lm_eval --model aimlapi-chat-completions \
        --model_args model=openai/gpt-4o-mini \
        --tasks gsm8k \
        --apply_chat_template

Only ``generate_until`` tasks are supported: the endpoint does not return
prompt logprobs.
"""

from __future__ import annotations

import logging
import os
from functools import cached_property
from urllib.parse import urlparse

from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion


eval_logger = logging.getLogger(__name__)

AIMLAPI_HOST = "api.aimlapi.com"
AIMLAPI_CHAT_COMPLETIONS_URL = f"https://{AIMLAPI_HOST}/v1/chat/completions"


def _check_aimlapi_url(base_url: str) -> str:
    """Only allow https://api.aimlapi.com URLs, so the API key is never sent elsewhere."""
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or parsed.hostname != AIMLAPI_HOST or parsed.port:
        raise ValueError(
            f"`base_url` for the AI/ML API backend must point to https://{AIMLAPI_HOST}, "
            f"got {base_url!r}. Use `local-chat-completions` for other servers."
        )
    return base_url


@register_model("aimlapi", "aimlapi-chat", "aimlapi-chat-completions")
class AIMLAPIChatCompletion(LocalChatCompletion):
    """Chat completions through AI/ML API (OpenAI-compatible).

    The API key is read from the ``AIMLAPI_API_KEY`` environment variable and
    sent as ``Authorization: Bearer <key>`` to ``https://api.aimlapi.com`` only.
    """

    def __init__(
        self,
        base_url=AIMLAPI_CHAT_COMPLETIONS_URL,
        tokenizer_backend=None,
        tokenized_requests=False,
        **kwargs,
    ):
        super().__init__(
            base_url=_check_aimlapi_url(base_url),
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            **kwargs,
        )

    @cached_property
    def api_key(self):
        """Override this property to return the API key for the API request."""
        key = os.environ.get("AIMLAPI_API_KEY", None)
        if not key:
            raise ValueError(
                "API key not found. Please set the `AIMLAPI_API_KEY` environment variable "
                "(keys: https://aimlapi.com/app/keys)."
            )
        return key

    def loglikelihood(self, requests, **kwargs):
        raise NotImplementedError(
            "Loglikelihood (and therefore `multiple_choice`-type tasks) is not supported "
            "by the AI/ML API chat-completions backend, as it does not return prompt logprobs."
        )
