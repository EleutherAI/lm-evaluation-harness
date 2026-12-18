import abc
import asyncio
import copy
import itertools
import json
import logging
import math
import os
import re
import ssl
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
)


try:
    import aiohttp
    import requests
    from aiohttp import ClientSession, ClientTimeout, TCPConnector
    from tenacity import retry, wait_exponential
    from tqdm import tqdm
    from tqdm.asyncio import tqdm_asyncio

    _REQUESTS_HTTP_ERROR: type[Exception] | None = requests.HTTPError
    _AIOHTTP_RESPONSE_ERROR: type[Exception] | None = aiohttp.ClientResponseError
    _NON_RETRYABLE_TRANSPORT_EXCEPTIONS: tuple[type[Exception], ...] = (
        ssl.SSLError,
        requests.exceptions.SSLError,
        aiohttp.ClientSSLError,
        aiohttp.ServerFingerprintMismatch,
    )
    _RETRYABLE_TRANSPORT_EXCEPTIONS: tuple[type[Exception], ...] = (
        TimeoutError,
        asyncio.TimeoutError,
        ConnectionError,
        requests.Timeout,
        requests.ConnectionError,
        requests.exceptions.ChunkedEncodingError,
        aiohttp.ClientConnectionError,
        aiohttp.ClientPayloadError,
    )
except ModuleNotFoundError:
    _REQUESTS_HTTP_ERROR = None
    _AIOHTTP_RESPONSE_ERROR = None
    _NON_RETRYABLE_TRANSPORT_EXCEPTIONS = (ssl.SSLError,)
    _RETRYABLE_TRANSPORT_EXCEPTIONS = (
        TimeoutError,
        asyncio.TimeoutError,
        ConnectionError,
    )


import base64
from importlib.util import find_spec
from io import BytesIO

from lm_eval import utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import TemplateLM
from lm_eval.models.utils import Collator, chunks, configure_pad_token


if TYPE_CHECKING:
    from PIL import Image
    from tenacity import RetryCallState

# Set a placeholder to use as model output when the returned answer is "None"
# This commonly occurs when the model runs out of tokens during the thinking
# process and returns an empty answer but no error.
# Default value is an empty string, but it can be edited if this is problematic.
LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER = os.environ.get(
    "LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", ""
)

RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429})
DEFAULT_MAX_RETRY_WAIT = 60.0
_INITIAL_BACKOFF_WAITS = (1.0, 1.0, 2.0, 4.0, 8.0)
_MAX_BACKOFF_WAIT = 10.0
_RETRY_BUDGET_EPSILON = 1e-9
_RETRY_AFTER_NUMERIC_RE = re.compile(r"^[0-9]+$", re.ASCII)
_HTTP_DAYS_SHORT = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_HTTP_DAYS_LONG = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_HTTP_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
_HTTP_MONTH_PATTERN = "|".join(_HTTP_MONTHS)
# RFC 9110 §5.6.7 HTTP-date formats: IMF-fixdate, obsolete RFC 850, and asctime()
_IMF_FIXDATE_RE = re.compile(
    rf"^{_HTTP_DAYS_SHORT}, ([0-9]{{2}}) ({_HTTP_MONTH_PATTERN}) ([0-9]{{4}}) "
    r"([0-9]{2}):([0-9]{2}):([0-9]{2}) GMT$",
    re.ASCII,
)
_RFC850_DATE_RE = re.compile(
    rf"^{_HTTP_DAYS_LONG}, ([0-9]{{2}})-({_HTTP_MONTH_PATTERN})-([0-9]{{2}}) "
    r"([0-9]{2}):([0-9]{2}):([0-9]{2}) GMT$",
    re.ASCII,
)
_ASCTIME_DATE_RE = re.compile(
    rf"^{_HTTP_DAYS_SHORT} ({_HTTP_MONTH_PATTERN}) ( [0-9]|[0-9]{{2}}) "
    r"([0-9]{2}):([0-9]{2}):([0-9]{2}) ([0-9]{4})$",
    re.ASCII,
)

eval_logger = logging.getLogger(__name__)

LogLikelihoodInputs = tuple[tuple[str, str], list[int], list[int]]


def _utc_now() -> datetime:
    """Return the current UTC time (indirected for deterministic tests)."""
    return datetime.now(timezone.utc)


def _default_retry_wait_budget(max_retries: int) -> float:
    """Compute the default cumulative retry wait budget for *max_retries* attempts.

    Returns at least ``DEFAULT_MAX_RETRY_WAIT`` (60s) and scales up when a caller
    explicitly configures ``max_retries`` high enough that normal exponential
    backoff alone exceeds 60s, preserving existing attempt counts without
    ``Retry-After``.
    """
    retries = max(0, max_retries - 1)
    if retries <= len(_INITIAL_BACKOFF_WAITS):
        backoff_total = sum(_INITIAL_BACKOFF_WAITS[:retries])
    else:
        backoff_total = sum(_INITIAL_BACKOFF_WAITS) + _MAX_BACKOFF_WAIT * (
            retries - len(_INITIAL_BACKOFF_WAITS)
        )
    return max(DEFAULT_MAX_RETRY_WAIT, backoff_total)


def _is_retryable_status_code(status_code: int) -> bool:
    """Return True for transient HTTP statuses (408, 429, and 5xx)."""
    return status_code in RETRYABLE_HTTP_STATUS_CODES or 500 <= status_code < 600


def _extract_http_error_info(
    exc: BaseException,
) -> tuple[int | None, Mapping[str, str] | None] | None:
    """Extract ``(status_code, headers)`` from an HTTP status error, or ``None``."""
    if _REQUESTS_HTTP_ERROR is not None and isinstance(exc, _REQUESTS_HTTP_ERROR):
        response = getattr(exc, "response", None)
        if response is None:
            return (None, None)
        return (
            getattr(response, "status_code", None),
            getattr(response, "headers", None),
        )

    if _AIOHTTP_RESPONSE_ERROR is not None and isinstance(exc, _AIOHTTP_RESPONSE_ERROR):
        return (getattr(exc, "status", None), getattr(exc, "headers", None))

    # Support SDK subclasses whose HTTP status exceptions expose an integer
    # ``status_code`` either directly on the exception or on ``exc.response``.
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        headers = getattr(exc, "headers", None)
        if headers is None and response is not None:
            headers = getattr(response, "headers", None)
        return (status_code, headers)

    resp_status = (
        getattr(response, "status_code", None) if response is not None else None
    )
    if isinstance(resp_status, int) and not isinstance(resp_status, bool):
        headers = getattr(exc, "headers", None)
        if headers is None:
            headers = getattr(response, "headers", None)
        return (resp_status, headers)

    return None


def _is_retryable_api_exception(exc: BaseException) -> bool:
    """Return True if *exc* is a transient HTTP or transport failure worth retrying."""
    if not isinstance(exc, Exception):
        return False

    http_info = _extract_http_error_info(exc)
    if http_info is not None:
        status_code, _ = http_info
        return isinstance(status_code, int) and _is_retryable_status_code(status_code)

    if isinstance(exc, _NON_RETRYABLE_TRANSPORT_EXCEPTIONS):
        return False

    return isinstance(exc, _RETRYABLE_TRANSPORT_EXCEPTIONS)


def _get_header_case_insensitive(
    headers: Mapping[str, str] | None, name: str
) -> str | None:
    """Look up a single header value case-insensitively; return None if absent or ambiguous."""
    if not headers:
        return None
    getall = getattr(headers, "getall", None)
    if callable(getall):
        values = getall(name, None)
        if not values or len(values) != 1:
            return None
        return values[0]

    target = name.lower()
    matches = [
        val
        for key, val in headers.items()
        if isinstance(key, str) and key.lower() == target
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def _add_years_utc(dt: datetime, years: int) -> datetime:
    """Shift *dt* by *years*, clamping Feb 29 to Feb 28 in non-leap years."""
    target_year = dt.year + years
    try:
        return dt.replace(year=target_year)
    except ValueError:
        return dt.replace(year=target_year, day=28)


def _parse_http_date(raw: str, current: datetime) -> datetime | None:
    """Parse an RFC 9110 §5.6.7 HTTP-date string into a UTC datetime, or None."""
    if match := _IMF_FIXDATE_RE.match(raw):
        day, month, year = int(match[1]), _HTTP_MONTHS[match[2]], int(match[3])
        hour, minute, second = int(match[4]), int(match[5]), int(match[6])
    elif match := _RFC850_DATE_RE.match(raw):
        day, month = int(match[1]), _HTTP_MONTHS[match[2]]
        two_digit_year = int(match[3])
        hour, minute, second = int(match[4]), int(match[5]), int(match[6])
        base_year = (current.year // 100) * 100 + two_digit_year
        cutoff = _add_years_utc(current, 50)
        for candidate_year in (base_year + 100, base_year, base_year - 100):
            try:
                candidate = datetime(
                    candidate_year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                    tzinfo=timezone.utc,
                )
            except ValueError:
                continue
            if candidate <= cutoff:
                return candidate
        return None
    elif match := _ASCTIME_DATE_RE.match(raw):
        month, day = _HTTP_MONTHS[match[1]], int(match[2])
        hour, minute, second, year = (
            int(match[3]),
            int(match[4]),
            int(match[5]),
            int(match[6]),
        )
    else:
        return None

    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_retry_after(
    headers: Mapping[str, str] | None,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse an RFC 9110 ``Retry-After`` header (delay-seconds or HTTP-date) into seconds.

    Returns ``None`` when the header is absent or malformed so callers fall back
    to normal exponential backoff.
    """
    raw = _get_header_case_insensitive(headers, "Retry-After")
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw:
        return None

    if _RETRY_AFTER_NUMERIC_RE.match(raw):
        trimmed = raw.lstrip("0") or "0"
        if len(trimmed) > 18:
            return math.inf
        return float(int(trimmed))

    current = now if now is not None else _utc_now()
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    retry_dt = _parse_http_date(raw, current)
    if retry_dt is None:
        return None
    return max(0.0, (retry_dt - current).total_seconds())


class _APIRetryPolicy:
    """Stateless retry policy shared by synchronous and asynchronous API calls.

    Relies on tenacity's per-invocation ``RetryCallState`` (``upcoming_sleep``
    and ``idle_for``) so concurrent async tasks maintain isolated retry budgets.
    """

    def __init__(
        self,
        *,
        max_retries: int,
        max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT,
        fallback_wait: Callable[["RetryCallState"], float] | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.max_retry_wait = float(max_retry_wait)
        self._fallback_wait = (
            fallback_wait
            if fallback_wait is not None
            else wait_exponential(multiplier=0.5, min=1, max=10)
        )

    def should_retry(self, retry_state: "RetryCallState") -> bool:
        outcome = retry_state.outcome
        if outcome is None or not outcome.failed:
            return False
        exc = outcome.exception()
        return exc is not None and _is_retryable_api_exception(exc)

    def _compute_next_delay(self, retry_state: "RetryCallState") -> tuple[float, bool]:
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None and outcome.failed else None
        if exc is not None:
            http_info = _extract_http_error_info(exc)
            if http_info is not None:
                _, headers = http_info
                retry_after = _parse_retry_after(headers)
                if retry_after is not None:
                    return (retry_after, True)
        return (float(self._fallback_wait(retry_state)), False)

    def wait_seconds(self, retry_state: "RetryCallState") -> float:
        delay, _ = self._compute_next_delay(retry_state)
        return delay

    def should_stop(self, retry_state: "RetryCallState") -> bool:
        if retry_state.attempt_number >= self.max_retries:
            return True

        if hasattr(retry_state, "upcoming_sleep"):
            delay = float(retry_state.upcoming_sleep)
        else:
            delay, _ = self._compute_next_delay(retry_state)
        spent = float(getattr(retry_state, "idle_for", 0.0))
        remaining = max(0.0, self.max_retry_wait - spent)
        if not math.isfinite(delay) or delay > remaining + _RETRY_BUDGET_EPSILON:
            eval_logger.warning(
                f"Retry delay ({delay:.2f}s) exceeds remaining retry wait budget "
                f"({remaining:.2f}s); stopping retries."
            )
            return True

        return False


# utility class to keep track of json encoded chats
class JsonChatStr(NamedTuple):
    prompt: str

    def encode(self, encoding):
        return self.prompt.encode(encoding)


def create_image_prompt(
    imgs: list["Image.Image"], chat: dict, fmt: str = "PNG"
) -> dict:
    """

    Parameters
    ----------
    img : list[PIL.Image.Image]
        The list of images to encode to base64
    chat : dict
    fmt : str, optional
        Any format Pillow understands (e.g. "PNG", "JPEG").
        Defaults to "PNG".

    Returns:
    -------
    dict
    """
    images = []
    for img in imgs:
        buf = BytesIO()
        img.save(buf, format=fmt)
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        img_dict = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}", "detail": "auto"},
        }
        images.append(img_dict)

    # With images, we need "content" to be a list of dicts with
    # "type" and "text"/"image_url".
    # currently we do not support few-shots so only one user message
    # text content also has <image> placeholders, which apparently is not necessary for API class (confirm)

    if isinstance(chat[-1]["content"], list):
        chat[-1]["content"] = images + chat[-1]["content"]
    else:
        text_content = {"type": "text", "text": chat[-1]["content"]}
        chat[-1]["content"] = images + [text_content]
    chat[-1].pop("type", None)
    return chat


class TemplateAPI(TemplateLM):
    MULTIMODAL = True

    def __init__(
        self,
        model: str | None = None,
        pretrained: str
        | None = None,  # `model` takes precedence over `pretrained` when passed.
        base_url: str | None = None,
        tokenizer: str | None = None,
        # Loglikelihood tasks require a tokenizer to calculate context lengths,
        # however the requests can be sent as a string if the API doesn't support token inputs.
        # use tokenized_requests=False
        tokenizer_backend: Literal["tiktoken", "huggingface", "remote", "None", "none"]
        | None = "huggingface",
        truncate: bool = False,
        # number of concurrent requests. More useful if not batching
        num_concurrent: int = 1,
        max_retries: int = 3,
        max_gen_toks: int = 256,
        batch_size: str | int = 1,
        seed: int = 1234,
        max_length: int | None = 2048,
        add_bos_token: bool = False,
        custom_prefix_token_id: int | None = None,
        # send the requests as tokens or strings
        tokenized_requests: bool = True,
        trust_remote_code: bool = False,
        revision: str | None = "main",
        use_fast_tokenizer: bool = True,
        verify_certificate: bool = True,
        ca_cert_path: str | None = None,
        auth_token: str | None = None,
        eos_string: str | None = None,
        # timeout in seconds
        timeout: int = 300,
        header: dict[str, str] | None = None,
        max_images: int = 1,
        max_retry_wait: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        missing_packages = [
            pkg
            for pkg in ["aiohttp", "tqdm", "tenacity", "requests"]
            if find_spec(pkg) is None
        ]
        if missing_packages:
            raise ModuleNotFoundError(
                f"Attempted to use an API model, but the required packages {missing_packages} are not installed. "
                'Please install these via `pip install lm-eval[api]` or `pip install -e ."[api]"`'
            )
        self.model = model or pretrained
        self.base_url = base_url
        self.tokenizer = tokenizer
        self._header = header
        if not isinstance(batch_size, int) and "auto" in batch_size:
            eval_logger.warning(
                "Automatic batch size is not supported for API models. Defaulting to batch size 1."
            )
            self._batch_size = 1
        elif int(batch_size) > 1:
            eval_logger.warning(
                "Batch size > 1 detected. Ensure your API supports batched requests with varying total sequence lengths."
            )
            self._batch_size = int(batch_size)
        else:
            self._batch_size = int(batch_size)
        self._truncate = truncate
        self._max_gen_toks = int(max_gen_toks)
        self._seed = int(seed)
        # max_length - 1 as we always have 1 token for generation
        eval_logger.info(f"Using max length {max_length} - 1")
        self.max_length = max_length - 1
        if int(num_concurrent) <= 1:
            eval_logger.info(
                "Concurrent requests are disabled. To enable concurrent requests, set `num_concurrent` > 1."
            )
        self._concurrent = int(num_concurrent)
        self.tokenizer_backend = (
            None if tokenizer_backend in ("None", "none") else tokenizer_backend
        )
        self.add_bos_token = add_bos_token
        self.custom_prefix_token_id = custom_prefix_token_id
        self.tokenized_requests = tokenized_requests
        self.max_retries = int(max_retries)
        if max_retry_wait is None:
            self.max_retry_wait = _default_retry_wait_budget(self.max_retries)
        else:
            if isinstance(max_retry_wait, bool):
                raise TypeError(
                    f"max_retry_wait must be a finite non-negative number, got {max_retry_wait!r}"
                )
            self.max_retry_wait = float(max_retry_wait)
            if not math.isfinite(self.max_retry_wait) or self.max_retry_wait < 0:
                raise ValueError(
                    f"max_retry_wait must be a finite non-negative number, got {max_retry_wait!r}"
                )
        self.verify_certificate = verify_certificate
        self.ca_cert_path = ca_cert_path
        self.auth_token = auth_token
        self._eos_string = eos_string
        self.timeout = int(timeout)
        self.max_images = int(max_images)

        eval_logger.info(f"Using tokenizer {self.tokenizer_backend}")
        if self.tokenizer_backend is None:
            self.tokenizer = None
            self.tokenized_requests = False
        else:
            if self.tokenizer is None:
                if self.tokenizer_backend == "huggingface":
                    import transformers

                    self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                        self.tokenizer or self.model,
                        trust_remote_code=trust_remote_code,
                        revision=revision,
                        use_fast=use_fast_tokenizer,
                    )
                    # Not used as the API will handle padding but to mirror the behavior of the HFLM
                    self.tokenizer = configure_pad_token(self.tokenizer)
                elif self.tokenizer_backend == "tiktoken":
                    try:
                        import tiktoken

                        self.tokenizer = tiktoken.encoding_for_model(self.model)
                    except ModuleNotFoundError as e:
                        raise ModuleNotFoundError(
                            "Attempted to use 'openai' LM type, but the package `tiktoken` is not installed. "
                            "Please install it via `pip install lm-eval[api]` or `pip install -e .[api]`."
                        ) from e
                    if "openai" not in self.base_url:
                        eval_logger.warning(
                            f"Passed `base_url={self.base_url}` but using (OpenAI) Tiktoken tokenizer backend. "
                            "Pass `tokenizer_backend=huggingface` and provide the HF tokenizer name if your model does not use Tiktoken."
                        )
                elif self.tokenizer_backend == "remote":
                    from lm_eval.utils import RemoteTokenizer

                    if not self.base_url:
                        raise ValueError(
                            "base_url is required for remote tokenizer backend"
                        )
                    self.tokenizer = RemoteTokenizer(
                        self.base_url,
                        self.timeout,
                        self.verify_certificate,
                        self.ca_cert_path,
                        self.auth_token,
                    )
                    eval_logger.info(f"Using remote tokenizer from {self.base_url}")
            else:
                import transformers

                assert isinstance(tokenizer, str), "tokenizer must be a string"
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    tokenizer,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    use_fast=use_fast_tokenizer,
                )

    @abc.abstractmethod
    def _create_payload(
        self,
        messages: list[list[int]] | list[dict] | list[str] | str,
        *,
        generate: bool = True,
        gen_kwargs: dict | None = None,
        seed: int = 1234,
        eos: str | None = None,
        **kwargs,
    ) -> dict:
        """This method is responsible for creating the json payload that will be sent to the API."""
        raise NotImplementedError

    def create_message(
        self,
        messages: list[list[int]] | list[str] | list[JsonChatStr],
        generate=False,
    ) -> list[list[int]] | list[dict] | list[str] | str:
        """Helper method to transform the prompt into the expected API input format. messages consist of batched requests"""
        if isinstance(messages[0], JsonChatStr):
            # for chat completions we need to decode the json string to list[dict,...]
            assert self._batch_size == 1, (
                "non-tokenized chat requests are only supported with batch_size=1"
            )
            # list[dict["role":..., "content":...],...]
            return json.loads(messages[0].prompt)

        if not self.tokenized_requests:
            # if messages are tokenized:
            if isinstance(messages[0][0], int):
                # assuming decoding is lossless. However, this is only for loglikelihood requests
                # as we need to compute the context length. For generations, we don't need to tokenize.
                messages = self.decode_batch(messages)
            if self._batch_size <= 1:
                # if batch is 1 return str
                return messages[0]
            else:
                # list[str,...]
                return messages

        # list[list[int], ...]
        return messages

    @staticmethod
    @abc.abstractmethod
    def parse_logprobs(
        outputs: Any | list[Any],
        tokens: list[list[int]] | None = None,
        ctxlen: list[int] | None = None,
        **kwargs,
    ) -> list[tuple[float, bool]]:
        """Method used to parse the logprobs from the (batched) API response. This method should return a list of tuples"""
        raise NotImplementedError

    @staticmethod
    @abc.abstractmethod
    def parse_generations(outputs: Any | list[Any], **kwargs) -> list[str]:
        """Method used to parse the generations from the (batched) API response. This method should return a list of str"""
        raise NotImplementedError

    @cached_property
    def api_key(self) -> str:
        """Override this property to return the API key for the API request."""
        return ""

    @cached_property
    def header(self) -> dict:
        """Override this property to return the headers for the API request."""
        return self._header or {"Authorization": f"Bearer {self.api_key}"}

    @property
    def tokenizer_name(self) -> str:
        """Must be defined for LM subclasses which implement Chat Templating.
        Should return the name of the tokenizer or chat template used.
        Used only to properly fingerprint caches when requests are being cached with `--cache_requests`, otherwise not used.
        """
        return ""

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str | JsonChatStr | list[dict]:
        """Applies a chat template to a list of chat history between user and model."""
        if self.tokenizer_backend == "huggingface" and self.tokenized_requests:
            return self.tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
            )
        elif self.tokenizer_backend == "remote" and self.tokenized_requests:
            return chat_history
        else:
            # bit of a hack. We'll load back before sending to the API
            return JsonChatStr(json.dumps(chat_history, ensure_ascii=False))

    @cached_property
    def eot_token_id(self) -> int | None:
        if self.tokenizer is None:
            return None
        else:
            if self.tokenizer_backend == "huggingface":
                return self.tokenizer.eos_token_id
            elif self.tokenizer_backend == "tiktoken":
                return self.tokenizer.eot_token
            elif self.tokenizer_backend == "remote":
                return self.tokenizer.eos_token_id

    @cached_property
    def eos_string(self) -> str | None:
        if self._eos_string:
            return self._eos_string
        elif self.tokenizer is not None:
            if self.tokenizer_backend == "huggingface":
                return self.tokenizer.eos_token
            elif self.tokenizer_backend == "tiktoken":
                return self.tokenizer.decode([self.tokenizer.eot_token])
            elif self.tokenizer_backend == "remote":
                return self.tokenizer.eos_token
        else:
            eval_logger.warning(
                "Cannot determine EOS string to pass to stop sequence. Manually set by passing `eos_string` to model_args."
            )
            return None

    @cached_property
    def prefix_token_id(self) -> int | None:
        if self.tokenizer is None:
            return None
        else:
            if self.custom_prefix_token_id is not None:
                return self.custom_prefix_token_id
            if self.tokenizer_backend == "huggingface":
                if self.tokenizer.bos_token_id is not None:
                    return self.tokenizer.bos_token_id
                return self.tokenizer.eos_token_id
            elif self.tokenizer_backend == "remote":
                return self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
            else:
                return self.tokenizer.eot_token

    def tok_encode(
        self,
        string: str,
        left_truncate_len: int | None = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
        **kwargs,
    ) -> list[list[int]] | list[int] | list[str]:
        if self.tokenizer_backend is None:
            return [string]
        elif self.tokenizer_backend == "huggingface":
            # by default for CausalLM - false or self.add_bos_token is set
            if not add_special_tokens:
                add_special_tokens = self.add_bos_token or False
            encoding: list[list[int]] | list[int] = self.tokenizer(
                string,
                add_special_tokens=add_special_tokens,
                truncation=truncation,
                return_attention_mask=False,
            ).input_ids

            # left-truncate the encoded context to be at most `left_truncate_len` tokens long
            if left_truncate_len:
                if not isinstance(string, str):
                    encoding = [enc[-left_truncate_len:] for enc in encoding]
                else:
                    encoding = encoding[-left_truncate_len:]

            return encoding
        elif self.tokenizer_backend == "remote":
            if isinstance(string, str):
                encoding = self.tokenizer.encode(string)
            else:
                encoding = [self.tokenizer.encode(s) for s in string]

            if left_truncate_len:
                if isinstance(string, str):
                    encoding = encoding[-left_truncate_len:]
                else:
                    encoding = [enc[-left_truncate_len:] for enc in encoding]

            return encoding
        else:
            try:
                encoding = self.tokenizer.encode(string)
            except Exception:  # noqa: BLE001 - custom tokenizers use different errors for batches
                encoding = self.tokenizer.encode_batch(string)
            return encoding

    def decode_batch(self, tokens: list[list[int]]) -> list[str]:
        if self.tokenizer_backend == "huggingface":
            return self.tokenizer.batch_decode(tokens)
        elif self.tokenizer_backend == "tiktoken":
            return self.tokenizer.decode_batch(tokens)
        elif self.tokenizer_backend == "remote":
            return self.tokenizer.batch_decode(tokens)

    def _build_retry_decorator(
        self,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Create an isolated per-request retry decorator shared by sync and async paths."""
        max_retry_wait = getattr(self, "max_retry_wait", None)
        if max_retry_wait is None:
            max_retry_wait = _default_retry_wait_budget(self.max_retries)
        policy = _APIRetryPolicy(
            max_retries=self.max_retries,
            max_retry_wait=max_retry_wait,
        )

        def _before_sleep(retry_state: "RetryCallState") -> None:
            sleep_time = (
                retry_state.next_action.sleep
                if retry_state.next_action is not None
                else None
            )
            if sleep_time is not None:
                eval_logger.info(
                    f"Retry attempt {retry_state.attempt_number} in {sleep_time:.2f}s"
                )
            else:
                eval_logger.info(f"Retry attempt {retry_state.attempt_number}")

        return retry(
            retry=policy.should_retry,
            stop=policy.should_stop,
            wait=policy.wait_seconds,
            reraise=True,
            before_sleep=_before_sleep,
        )

    def model_call(
        self,
        messages: list[list[int]] | list[str] | list[JsonChatStr],
        *,
        generate: bool = True,
        gen_kwargs: dict | None = None,
        **kwargs,
    ) -> dict | None:
        # !!! Copy: shared dict for each request, need new object !!!
        gen_kwargs = copy.deepcopy(gen_kwargs)
        response = requests.post(
            self.base_url,
            json=self._create_payload(
                self.create_message(messages),
                generate=generate,
                gen_kwargs=gen_kwargs,
                seed=self._seed,
                eos=self.eos_string,
                **kwargs,
            ),
            headers=self.header,
            verify=self.verify_certificate,
            timeout=self.timeout,
            stream=True,
        )
        try:
            if not response.ok:
                try:
                    error_text = response.text
                except (
                    requests.RequestException,
                    UnicodeError,
                    LookupError,
                    TypeError,
                    OSError,
                ) as read_err:
                    error_text = f"<failed to read error body: {read_err!r}>"
                eval_logger.warning(
                    f"API request failed with status code {response.status_code}: {error_text}"
                )
            response.raise_for_status()
            return response.json()
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

    async def amodel_call(
        self,
        session: "ClientSession",
        sem: asyncio.Semaphore,
        messages: list[list[int]] | list[str] | list[JsonChatStr],
        *,
        generate: bool = True,
        cache_keys: list | None = None,
        ctxlens: list[int] | None = None,
        gen_kwargs: dict | None = None,
        **kwargs,
    ) -> list[str] | list[tuple[float, bool]] | None:
        # !!! Copy: shared dict for each request, need new object !!!
        gen_kwargs = copy.deepcopy(gen_kwargs)
        payload = self._create_payload(
            self.create_message(messages),
            generate=generate,
            gen_kwargs=gen_kwargs,
            seed=self._seed,
            **kwargs,
        )
        cache_method = "generate_until" if generate else "loglikelihood"
        acquired = await sem.acquire()
        try:
            async with session.post(
                self.base_url,
                json=payload,
                headers=self.header,
            ) as response:
                if not response.ok:
                    try:
                        error_text = await response.text()
                    except UnicodeDecodeError:
                        try:
                            error_text = await response.text(errors="replace")
                        except (
                            aiohttp.ClientError,
                            UnicodeError,
                            LookupError,
                            OSError,
                            TimeoutError,
                            asyncio.TimeoutError,
                            TypeError,
                        ) as read_err:
                            error_text = f"<failed to read error body: {read_err!r}>"
                    except (
                        aiohttp.ClientError,
                        UnicodeError,
                        LookupError,
                        OSError,
                        TimeoutError,
                        asyncio.TimeoutError,
                        TypeError,
                    ) as read_err:
                        error_text = f"<failed to read error body: {read_err!r}>"
                    eval_logger.warning(
                        f"API request failed! Status code: {response.status}, "
                        f"Response text: {error_text}"
                    )
                response.raise_for_status()
                outputs = await response.json()
            tmp_answers = (
                self.parse_generations(
                    outputs=outputs,
                )
                if generate
                else self.parse_logprobs(
                    outputs=outputs,
                    tokens=messages,
                    ctxlens=ctxlens,
                )
            )

            # Convert `None`` values to `LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER` string to maintain consistency
            answers = []
            for a in tmp_answers:
                if a is None:
                    eval_logger.warning(
                        f"API returned null content. Content filled with `LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER = {LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER}`. Check reasoning_content field or generation limits."
                    )
                    answers.append(LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER)
                else:
                    answers.append(a)

            if cache_keys:
                for res, cache in zip(answers, cache_keys, strict=False):
                    self.cache_hook.add_partial(cache_method, cache, res)
            return answers
        except Exception as e:
            eval_logger.error(
                f"Exception: {e!r}, {locals().get('outputs', '(no outputs)')}"
            )
            raise
        finally:
            if acquired:
                sem.release()

    def batch_loglikelihood_requests(
        self, chunks: Iterable[list[LogLikelihoodInputs]]
    ) -> tuple[list[list[int]], list[int], list[tuple[str, str]]]:
        inputs = []
        ctxlens = []
        cache_keys = []
        for chunk in chunks:
            for cache_key, context_enc, continuation_enc in chunk:
                # max_length - 1 as we always have 1 token for generation
                inp = (context_enc + continuation_enc)[-self.max_length :]
                if len(inp) < len(context_enc + continuation_enc):
                    eval_logger.warning(
                        f"Context length ({len(context_enc)}) + continuation length ({len(continuation_enc)}) > max_length ({self.max_length}). Left truncating context."
                    )
                ctxlen = len(context_enc) - max(
                    0, len(context_enc) + len(continuation_enc) - self.max_length
                )

                inputs.append(inp)
                ctxlens.append(ctxlen)
                cache_keys.append(cache_key)
        return inputs, ctxlens, cache_keys

    async def get_batched_requests(
        self,
        requests: list,
        cache_keys: list,
        *,
        generate: bool = True,
        ctxlens: list[int] | None = None,
        **kwargs,
    ) -> list[list[str]] | list[list[tuple[float, bool]]]:
        ctxlens = ctxlens or [None] * len(requests)
        conn = TCPConnector(limit=self._concurrent, ssl=self.verify_certificate)
        sem = asyncio.Semaphore(self._concurrent)
        async with ClientSession(
            connector=conn, timeout=ClientTimeout(total=self.timeout)
        ) as session:
            # Create tasks for each batch of requests with isolated retry budgets
            tasks = [
                asyncio.create_task(
                    self._build_retry_decorator()(self.amodel_call)(
                        session=session,
                        sem=sem,
                        messages=message,
                        cache_keys=cache_key,
                        generate=generate,
                        ctxlens=ctxlen,
                        **kwargs,
                    )
                )
                for message, cache_key, ctxlen in zip(
                    chunks(requests, n=self._batch_size),
                    chunks(cache_keys, n=self._batch_size),
                    chunks(ctxlens, n=self._batch_size),
                    strict=False,
                )
            ]

            return await tqdm_asyncio.gather(*tasks, desc="Requesting API")

    def _loglikelihood_tokens(self, requests, **kwargs) -> list[tuple[float, bool]]:
        assert self.tokenizer is not None, (
            "Tokenizer is required for loglikelihood tasks to compute context lengths."
        )
        res = []

        def _collate(req: LogLikelihoodInputs):
            """Defines the key for the sorted method"""
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end

            toks = req[1] + req[2]
            return -len(toks), tuple(toks)

        re_ord = Collator(
            requests,
            sort_fn=_collate,
            group_by=None,
        )
        # if concurrent then we'll batch in the async context
        chunked = re_ord.get_batched(n=self._batch_size if self._concurrent <= 1 else 0)
        if self._concurrent <= 1:
            pbar = tqdm(desc="Requesting API", total=len(requests))
            for chunk in chunked:
                inputs, ctxlens, cache_keys = self.batch_loglikelihood_requests([chunk])

                outputs = self._build_retry_decorator()(self.model_call)(
                    messages=inputs, generate=False
                )
                if isinstance(outputs, dict):
                    outputs = [outputs]
                for answer_, cache_key in zip(
                    self.parse_logprobs(
                        outputs=outputs, tokens=inputs, ctxlens=ctxlens
                    ),
                    cache_keys,
                    strict=False,
                ):
                    if answer_ is not None:
                        res.append(answer_)
                        # cache requests that aren't from a loglikelihood_rolling request
                        if cache_key is not None:
                            self.cache_hook.add_partial(
                                "loglikelihood", cache_key, answer_
                            )
                        pbar.update(1)
        else:
            inputs, ctxlens, cache_keys = self.batch_loglikelihood_requests(chunked)
            res = itertools.chain.from_iterable(
                asyncio.run(
                    self.get_batched_requests(
                        inputs, cache_keys, generate=False, ctxlens=ctxlens
                    )
                )
            )

        return re_ord.get_original(res)

    def generate_until(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[str]:
        res = []

        def _collate_gen(_requests):
            # sort by the length of the non-tokenized contexts
            return -len(_requests[0])

        # Let the API deal with tokenization
        if len(requests[0].args) > 2:
            assert self.tokenizer is None, (
                "tokenizer is not supported for multimodal requests yet!"
            )
            eval_logger.info(
                f"Using max_images {self.max_images}. Set in the model args."
            )
            requests, all_gen_kwargs, auxiliary_args = zip(
                *(req.args for req in requests), strict=False
            )
            requests = tuple(
                JsonChatStr(
                    json.dumps(
                        create_image_prompt(
                            y["visual"][: self.max_images], json.loads(x.prompt)
                        )
                    )
                )
                for x, y in zip(requests, auxiliary_args, strict=False)
            )
        else:
            requests, all_gen_kwargs = zip(
                *(req.args for req in requests), strict=False
            )
        if self.tokenized_requests:
            encodings_list = self.tok_encode(
                requests, add_special_tokens=self.add_bos_token
            )
            if self.add_bos_token and self.tokenizer_backend == "huggingface":
                # add_special_tokens may leave BOS insertion disabled in the tokenizer.
                bos_id = self.tokenizer.bos_token_id
                if bos_id is not None:
                    encodings_list = [
                        ids if ids[:1] == [bos_id] else [bos_id, *ids]
                        for ids in encodings_list
                    ]
        else:
            encodings_list = [None] * len(requests)
        requests = [
            (a, b, c)
            for a, b, c in zip(requests, all_gen_kwargs, encodings_list, strict=False)
        ]

        re_ord = Collator(
            requests,
            sort_fn=_collate_gen,
            group_by="gen_kwargs",
        )
        chunked = re_ord.get_batched(
            n=self._batch_size if self._concurrent <= 1 else 0, batch_fn=None
        )
        if not self.tokenized_requests:
            eval_logger.info(
                "Tokenized requests are disabled. Context + generation length is not checked."
            )
        if self._concurrent <= 1:
            pbar = tqdm(desc="Requesting API", total=len(requests))
            for chunk in chunked:
                contexts, all_gen_kwargs, encodings_list = zip(*chunk, strict=False)
                if self.tokenized_requests:
                    max_gen_toks = all_gen_kwargs[0].get(
                        "max_gen_toks", self._max_gen_toks
                    )
                    max_context_len = self.max_length - max_gen_toks

                    encodings_list = [x[-max_context_len:] for x in encodings_list]

                    if any(
                        len(x) + max_gen_toks > self.max_length for x in encodings_list
                    ):
                        eval_logger.warning(
                            f"Some contexts exceeded (max length: ({self.max_length}) - max_gen_toks: ({max_gen_toks}). They were left truncated."
                        )

                req = encodings_list if self.tokenized_requests else contexts
                outputs = self._build_retry_decorator()(self.model_call)(
                    messages=req,
                    generate=True,
                    gen_kwargs=copy.deepcopy(all_gen_kwargs[0]),
                )
                for generated_text, context in zip(
                    self.parse_generations(
                        outputs=outputs,
                        contexts=contexts,
                    ),
                    contexts,
                    strict=False,
                ):
                    # Always append to res to maintain the correct number of items
                    # even if generation failed (generated_text is None)
                    if generated_text is None:
                        eval_logger.warning(
                            f"API returned null content. Content filled with `LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER = {LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER}`. Check reasoning_content field or generation limits."
                        )
                        # Patch "None" answer with consistent value (async and sync calls)
                        res.append(LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER)
                    else:
                        res.append(generated_text)

                    # partial caching only for successful generations
                    if generated_text is not None and context is not None:
                        self.cache_hook.add_partial(
                            "generate_until",
                            (context, all_gen_kwargs[0]),
                            generated_text,
                        )
                    pbar.update(1)
        else:
            for chunk in chunked:
                contexts, all_gen_kwargs, encodings_list = zip(*chunk, strict=False)
                if self.tokenized_requests:
                    max_gen_toks = all_gen_kwargs[0].get(
                        "max_gen_toks", self._max_gen_toks
                    )
                    max_context_len = self.max_length - max_gen_toks

                    encodings_list = [x[-max_context_len:] for x in encodings_list]

                    if any(
                        len(x) + max_gen_toks > self.max_length for x in encodings_list
                    ):
                        eval_logger.warning(
                            f"Some contexts exceeded (max length: ({self.max_length}) - max_gen_toks ({max_gen_toks}). They were left truncated."
                        )

                req = encodings_list if self.tokenized_requests else contexts
                results = itertools.chain.from_iterable(
                    asyncio.run(
                        self.get_batched_requests(
                            req,
                            cache_keys=[(ctx, all_gen_kwargs[0]) for ctx in contexts],
                            generate=True,
                            gen_kwargs=copy.deepcopy(all_gen_kwargs[0]),
                        )
                    )
                )
                # Append results to res list
                res.extend(results)

        return re_ord.get_original(res)

    def loglikelihood_rolling(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[float]:
        loglikelihoods = []

        for (string,) in tqdm([req.args for req in requests], disable=disable_tqdm):
            rolling_token_windows = list(
                map(
                    utils.make_disjoint_window,
                    utils.get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        # max_seq_len - (1 for context)
                        max_seq_len=self.max_length - 1,
                        context_len=1,
                    ),
                )
            )

            # TODO: Right now, we pass single EOT token to the Encoder and the full context to the decoder, in seq2seq case
            rolling_token_windows = [(None,) + x for x in rolling_token_windows]

            string_nll = self._loglikelihood_tokens(
                rolling_token_windows,
                disable_tqdm=True,
            )

            # discard is_greedy
            string_nll = [x[0] for x in string_nll]

            string_nll = sum(string_nll)
            loglikelihoods.append(string_nll)

            # cache this loglikelihood_rolling request
            self.cache_hook.add_partial("loglikelihood_rolling", (string,), string_nll)
        return loglikelihoods
