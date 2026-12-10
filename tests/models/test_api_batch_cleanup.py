import asyncio

import pytest

from lm_eval.models.openai_completions import LocalCompletionsAPI


def _api():
    return LocalCompletionsAPI(
        model="local-test",
        base_url="http://localhost:1/v1/completions",
        tokenizer_backend=None,
        num_concurrent=2,
        max_retries=1,
    )


@pytest.mark.parametrize("cancel_parent", [False, True])
def test_failed_batch_finishes_siblings_before_closing_session(
    monkeypatch, cancel_parent
):
    async def run():
        api = _api()
        sibling_started = asyncio.Event()
        finish_sibling = asyncio.Event()
        sibling_tasks = []
        cleanup_session_states = []

        async def request(*, messages, session, **kwargs):
            if messages == ["fail"]:
                await sibling_started.wait()
                raise ValueError("request failed")
            sibling_tasks.append(asyncio.current_task())
            sibling_started.set()
            try:
                await finish_sibling.wait()
                return ["complete"]
            finally:
                cleanup_session_states.append(session.closed)

        monkeypatch.setattr(api, "amodel_call", request)
        messages = ["pending", "pending"] if cancel_parent else ["fail", "pending"]
        batch = asyncio.create_task(api.get_batched_requests(messages, [None, None]))
        await sibling_started.wait()
        if cancel_parent:
            batch.cancel()
        try:
            with pytest.raises(asyncio.CancelledError if cancel_parent else ValueError):
                await batch
            assert all(task.done() for task in sibling_tasks)
            assert cleanup_session_states == [False] * len(sibling_tasks)
        finally:
            # Clean up the baseline's leaked tasks even when the regression fails.
            finish_sibling.set()
            await asyncio.gather(*sibling_tasks, return_exceptions=True)

    asyncio.run(run())


def test_successful_batches_keep_request_order(monkeypatch):
    async def run():
        api = _api()
        second_started = asyncio.Event()

        async def request(*, messages, **kwargs):
            if messages == ["first"]:
                await second_started.wait()
            else:
                second_started.set()
            return messages

        monkeypatch.setattr(api, "amodel_call", request)
        assert await api.get_batched_requests(["first", "second"], [None, None]) == [
            ["first"],
            ["second"],
        ]

    asyncio.run(run())
