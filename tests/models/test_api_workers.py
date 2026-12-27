import asyncio
from collections import Counter

import pytest

from lm_eval.models.openai_completions import LocalCompletionsAPI


@pytest.mark.parametrize("generate", [True, False])
def test_api_workers_bound_pending_batches_and_preserve_order(generate):
    async def run():
        model = LocalCompletionsAPI(
            model="test",
            tokenizer_backend=None,
            num_concurrent=2,
            batch_size=2,
            max_retries=1,
        )
        messages = list(range(17))
        keys = [str(i) for i in messages]
        contexts = [i + 1 for i in messages]
        seen = []
        release = asyncio.Event()

        async def call(*, messages, cache_keys, ctxlens, generate, sem, **kwargs):
            seen.append(asyncio.current_task())
            async with sem:
                assert cache_keys == [str(i) for i in messages]
                assert ctxlens == [i + 1 for i in messages]
                if messages[0] == 0:
                    await release.wait()
                elif messages[0] == 4:
                    release.set()
                return cache_keys if generate else [(float(i), True) for i in messages]

        model.amodel_call = call
        results = await asyncio.wait_for(
            model.get_batched_requests(
                messages, keys, ctxlens=contexts, generate=generate
            ),
            timeout=5,
        )
        assert len(set(seen)) == 2
        expected = keys if generate else [(float(i), True) for i in messages]
        assert results == [expected[i : i + 2] for i in range(0, len(messages), 2)]

    asyncio.run(run())


def test_api_worker_retries_only_failed_batch():
    async def run():
        model = LocalCompletionsAPI(
            model="test",
            tokenizer_backend=None,
            num_concurrent=2,
            batch_size=1,
            max_retries=2,
        )
        attempts = Counter()

        async def call(*, messages, **kwargs):
            key = messages[0]
            attempts[key] += 1
            if key == "b" and attempts[key] == 1:
                raise TimeoutError
            return messages

        model.amodel_call = call
        assert await model.get_batched_requests([], []) == []
        assert await model.get_batched_requests(list("abc"), list("abc")) == [
            ["a"],
            ["b"],
            ["c"],
        ]
        assert attempts == {"a": 1, "b": 2, "c": 1}

    asyncio.run(run())
