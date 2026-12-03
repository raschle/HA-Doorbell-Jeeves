from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from custom_components.ha_doorbell_jeeves.openai_client import OpenAIRealtimeClient


class _FakeWS:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.response_calls = 0
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=self._create_item))
        self.response = SimpleNamespace(create=self._create_response)

    async def _create_item(self, *, item: dict[str, Any]) -> None:
        self.items.append(item)

    async def _create_response(self) -> None:
        self.response_calls += 1


class _Event:
    def __init__(self, *, call_id: str, name: str, arguments: str) -> None:
        self.call_id = call_id
        self.name = name
        self.arguments = arguments


def _build_client(on_tool_call: Any) -> OpenAIRealtimeClient:
    return OpenAIRealtimeClient(
        api_key="k",
        model="model",
        base_url=None,
        system_prompt="prompt",
        tools=[],
        voice="alloy",
        reference_images=[],
        on_audio_output=lambda _audio: None,
        on_tool_call=on_tool_call,
        on_session_end=lambda: None,
        on_transcript=lambda _role, _text: None,
    )


def test_openai_function_call_injects_pending_image_after_output() -> None:
    async def _run() -> None:
        async def _tool_call(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"success": True}

        client = _build_client(_tool_call)
        ws = _FakeWS()
        client._ws = ws
        client._connected = True
        client._pending_tool_image = ("aGVsbG8=", "image/jpeg")

        await client._handle_function_call(
            _Event(call_id="call-1", name="test_tool", arguments='{"confirm": true}')
        )

        assert ws.items[0]["type"] == "function_call_output"
        assert ws.items[1]["type"] == "message"
        assert ws.items[1]["content"][0]["type"] == "input_image"
        assert ws.items[1]["content"][0]["image_url"] == "data:image/jpeg;base64,aGVsbG8="
        assert ws.response_calls == 1
        assert client._pending_tool_image is None

    asyncio.run(_run())


def test_openai_function_call_handles_malformed_json_arguments() -> None:
    async def _run() -> None:
        captured: list[dict[str, Any]] = []

        async def _tool_call(_name: str, args: dict[str, Any]) -> dict[str, Any]:
            captured.append(args)
            return {"success": True}

        client = _build_client(_tool_call)
        ws = _FakeWS()
        client._ws = ws
        client._connected = True

        await client._handle_function_call(
            _Event(call_id="call-2", name="test_tool", arguments='{"broken-json"')
        )

        assert captured == [{}]
        assert ws.items[0]["type"] == "function_call_output"
        assert ws.response_calls == 1

    asyncio.run(_run())


def test_openai_connect_with_and_without_greeting() -> None:
    async def _run(greeting: str) -> None:
        client = _build_client(AsyncMock())
        turns = []
        client._on_turn_complete = turns.append
        ws = MagicMock()
        ws.session.update = AsyncMock()
        ws.conversation.item.create = AsyncMock()
        ws.response.create = AsyncMock()
        connection = MagicMock()
        connection.__aenter__.return_value = ws
        with patch("custom_components.ha_doorbell_jeeves.openai_client.openai.AsyncOpenAI") as sdk:
            sdk.return_value.realtime.connect.return_value = connection
            sdk.return_value.close = AsyncMock()
            if greeting:
                await client.connect(greeting_text=greeting)
            else:
                await client.connect()
            sdk.return_value.realtime.connect.assert_called_once_with(model="model")
            ws.session.update.assert_awaited_once()
            if greeting:
                ws.conversation.item.create.assert_awaited_once_with(item={
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": greeting}],
                })
                ws.response.create.assert_awaited_once_with(response={"tool_choice": "none"})
                await client._process_event(SimpleNamespace(
                    type="response.done", response=SimpleNamespace(status="completed")
                ))
                assert turns == [1]
                assert await client.enable_deferred_tools_after_greeting("Notify the homeowner")
                assert ws.response.create.await_count == 1  # No notification target configured.
            else:
                ws.conversation.item.create.assert_not_awaited()
                ws.response.create.assert_not_awaited()
            await client.disconnect()
            connection.__aexit__.assert_awaited_once()
            sdk.return_value.close.assert_awaited_once()

    asyncio.run(_run("Greet the visitor"))
    asyncio.run(_run(""))

@pytest.mark.parametrize("first_event", ["close", "error"])
def test_cloud_model_rejection_retries_before_greeting(first_event: str) -> None:
    async def _run() -> None:
        client = _build_client(AsyncMock())
        client._model = "gpt-realtime-2.1-mini"
        rejected, accepted = MagicMock(), MagicMock()
        denied_ws = rejected.__aenter__.return_value
        if first_event == "close":
            close = Close(3003, "invalid_request_error.model_not_found")
            denied_ws.recv = AsyncMock(side_effect=ConnectionClosedError(close, close, True))
        else:
            denied_ws.recv = AsyncMock(return_value=SimpleNamespace(
                type="error", error=SimpleNamespace(code="model_not_found")
            ))
        ws = accepted.__aenter__.return_value
        ws.recv = AsyncMock(return_value=SimpleNamespace(type="session.created"))
        ws.session.update = AsyncMock()
        ws.conversation.item.create = AsyncMock()
        ws.response.create = AsyncMock()
        with patch("custom_components.ha_doorbell_jeeves.openai_client.openai.AsyncOpenAI") as factory:
            sdk = factory.return_value
            sdk.base_url = "https://api.openai.com/v1/"
            sdk.close = AsyncMock()
            sdk.realtime.connect.side_effect = [rejected, accepted]
            await client.connect(greeting_text="Bonjour")
            assert sdk.realtime.connect.call_args_list == [
                call(model="gpt-realtime-2.1-mini"), call(model="gpt-realtime-mini")
            ]
            rejected.__aexit__.assert_awaited_once()
            denied_ws.conversation.item.create.assert_not_called()
            ws.response.create.assert_awaited_once()
            await client.disconnect()

    asyncio.run(_run())


def test_openai_media_state_across_response() -> None:
    async def _run() -> None:
        client = _build_client(AsyncMock())
        assert not client._vision_paused
        assert not client._tool_call_pending
        client._vision_paused = True
        await client._process_event(SimpleNamespace(type="response.created"))
        assert client.model_generating
        assert not client._vision_paused
        await client._process_event(SimpleNamespace(
            type="response.done", response=SimpleNamespace(status="completed")
        ))
        assert not client.model_generating

    asyncio.run(_run())

def test_openai_background_tool_turns_stay_silent() -> None:
    async def _run() -> None:
        client = _build_client(AsyncMock(return_value={"success": True}))
        client._connected = True
        client._ws = ws = MagicMock()
        ws.response.create = AsyncMock()
        ws.conversation.item.create = AsyncMock()
        notify = {"type": "function", "name": "notify_owner"}
        noop = {"type": "function", "name": "no_action_needed"}
        client._tools = [notify, noop, {"type": "function", "name": "switch_camera"}]
        await client.enable_deferred_tools_after_greeting("Notify the homeowner")
        request = ws.response.create.await_args.kwargs["response"]
        assert request["tools"] == [notify]
        assert request["output_modalities"] == ["text"]
        assert request["tool_choice"] == "required"
        await client._process_event(SimpleNamespace(
            type="response.created", response=SimpleNamespace(id="r", metadata=request["metadata"])
        ))
        await client._process_event(SimpleNamespace(
            type="response.function_call_arguments.done", response_id="r",
            call_id="call", name="notify_owner", arguments="{}"
        ))
        ws.conversation.item.create.assert_awaited_once()
        ws.response.create.assert_awaited_once()
        await client._process_event(SimpleNamespace(
            type="response.done", response=SimpleNamespace(id="r", status="completed")
        ))
        await client.inject_context("Check the door", monitor=True)
        assert ws.response.create.await_args.kwargs["response"]["tools"] == [notify, noop]

    asyncio.run(_run())


def test_reolink_microphone_resampling_preserves_duration_across_chunks() -> None:
    async def _run() -> None:
        client = _build_client(AsyncMock())
        client.send_audio = AsyncMock()
        for _ in range(50):
            await client.send_microphone_audio(bytes(640))
        samples = sum(len(call.args[0]) // 2 for call in client.send_audio.await_args_list)
        assert abs(samples - 24000) <= 1

    asyncio.run(_run())
