from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import custom_components.ha_doorbell_jeeves.gemini_client as gc_module
import custom_components.ha_doorbell_jeeves.session_manager as sm_module
import custom_components.ha_doorbell_jeeves.tools as tools_module
from custom_components.ha_doorbell_jeeves.const import (
    AUDIO_MODE_REOLINK,
    CONF_API_KEY,
    CONF_AUDIO_MODE,
    CONF_CAMERA_ENTITY,
    CONF_MEMORY_RETENTION_DAYS,
    CONF_MODEL,
    CONF_PROVIDER,
    CONF_SYSTEM_PROMPT,
    CONF_VISION_FPS,
    PROVIDER_GEMINI,
)
from custom_components.ha_doorbell_jeeves.session_manager import JeevesSessionManager


def test_switch_active_camera_restarts_existing_vision_loop(monkeypatch: Any) -> None:
    async def _run() -> None:
        import custom_components.ha_doorbell_jeeves.reolink_audio as reolink_audio

        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._vision_task = asyncio.create_task(asyncio.sleep(3600))
        manager._config = {CONF_VISION_FPS: 2.5}
        manager.hass = SimpleNamespace()
        async def _mock_start() -> None: pass
        async def _mock_stop() -> None: pass
        manager._audio_handler = SimpleNamespace(
            is_active=True,
            has_pending_audio=False,
            _camera_entity_id="camera.old",
            start=_mock_start,
            stop=_mock_stop,
        )
        manager._talk_monitor = None
        manager._interrupt_detector = None
        manager._client = SimpleNamespace(_model_generating=False)
        manager._active = True
        manager._camera_exists = lambda _entity_id: True

        async def _noop_stop_mic_forwarder() -> None:
            return None

        manager._stop_mic_forwarder = _noop_stop_mic_forwarder
        monkeypatch.setattr(reolink_audio, "find_reolink_entry_for_camera", lambda *_args: "")

        calls: dict[str, Any] = {}

        async def _fake_vision_loop(camera_entity_id: str, fps: float) -> None:
            calls["camera"] = camera_entity_id
            calls["fps"] = fps

        manager._vision_loop = _fake_vision_loop

        await manager._switch_active_camera("camera.new")
        await asyncio.sleep(0)

        assert manager._config[CONF_CAMERA_ENTITY] == "camera.new"
        assert calls == {"camera": "camera.new", "fps": 2.5}

        if manager._vision_task and not manager._vision_task.done():
            manager._vision_task.cancel()
            try:
                await manager._vision_task
            except asyncio.CancelledError:
                pass

    asyncio.run(_run())


def test_ptz_auto_return_uses_store_and_clears_tracking() -> None:
    async def _run() -> None:
        class _Services:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str, dict[str, Any]]] = []

            async def async_call(self, domain: str, service: str, data: dict[str, Any]) -> None:
                self.calls.append((domain, service, data))

        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        services = _Services()
        manager.hass = SimpleNamespace(services=services)
        manager.store = SimpleNamespace(
            camera_placements=[
                SimpleNamespace(entity_id="camera.front_ptz", ptz_return_to_monitor="button.front_return"),
                SimpleNamespace(entity_id="camera.side_ptz", ptz_return_to_monitor="script.side_return"),
            ]
        )
        manager._ptz_moved_cameras = {"camera.front_ptz", "camera.side_ptz"}

        await manager._ptz_auto_return()

        assert ("button", "press", {"entity_id": "button.front_return"}) in services.calls
        assert ("script", "turn_on", {"entity_id": "script.side_return"}) in services.calls
        assert manager._ptz_moved_cameras == set()

    asyncio.run(_run())


def test_restart_session_from_trigger_waits_for_stop_before_start() -> None:
    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._active = True
        manager._starting = False
        calls: list[str] = []

        async def _stop(reason: str) -> None:
            calls.append(f"stop:{reason}")
            manager._active = False

        async def _start() -> None:
            calls.append("start")

        manager.async_stop_session = _stop
        manager._safe_start_session = _start

        await manager._restart_session_from_trigger()

        assert calls == ["stop:restart requested by trigger", "start"]

    asyncio.run(_run())


def test_async_initialize_prewarms_shared_gemini_client(monkeypatch: Any) -> None:
    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._config = {
            CONF_PROVIDER: PROVIDER_GEMINI,
            CONF_API_KEY: "k",
            CONF_MODEL: "gemini-test-model",
            CONF_MEMORY_RETENTION_DAYS: 30,
        }

        async def _noop(*_args: Any, **_kwargs: Any) -> None:
            return None

        manager.store = SimpleNamespace(
            async_load=_noop,
            start_triggers=[],
            async_set_start_triggers=_noop,
        )
        manager._memory_store = SimpleNamespace(
            async_load=_noop,
            async_set_retention_days=_noop,
        )
        manager._event_store = SimpleNamespace(async_load=_noop)
        manager._notification_manager = SimpleNamespace(async_setup=_noop)
        manager._register_start_triggers = lambda: None

        called: list[tuple[str, str]] = []

        async def _fake_prewarm(_cls: Any, api_key: str, model: str) -> None:
            called.append((api_key, model))

        monkeypatch.setattr(
            gc_module.GeminiLiveClient,
            "prewarm_shared_client",
            classmethod(_fake_prewarm),
        )

        await manager.async_initialize()

        assert called == [("k", "gemini-test-model")]

    asyncio.run(_run())


def test_handle_model_turn_complete_starts_media_once() -> None:
    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._startup_media_pending = True
        manager._startup_media_camera_entity = "camera.entree"
        manager._startup_media_config = {"audio_mode": "reolink"}
        manager._notify_after_greeting = True
        manager._greeting_phase = True

        scheduled: list[asyncio.Future[Any] | asyncio.Task[Any] | Any] = []
        calls: list[str] = []

        async def _fake_start(camera_entity: str, config: dict[str, Any]) -> None:
            calls.append(f"media:{camera_entity}:{config['audio_mode']}")

        async def _fake_notify() -> None:
            calls.append("notify")

        async def _fake_enable_tools(notify_instruction: str = "") -> bool:
            calls.append(f"tools:{bool(notify_instruction)}")
            return True

        async def _fake_inject_refs() -> None:
            calls.append("refs")

        manager._start_session_media = _fake_start
        manager._client = SimpleNamespace(
            connected=True,
            enable_deferred_tools_after_greeting=_fake_enable_tools,
            inject_pending_reference_images=_fake_inject_refs,
        )
        manager.hass = SimpleNamespace(
            async_create_task=lambda coro: scheduled.append(coro) or coro
        )

        manager._handle_model_turn_complete(1)

        assert manager._startup_media_pending is False
        assert manager._startup_media_camera_entity == ""
        assert manager._startup_media_config is None
        assert manager._notify_after_greeting is False
        assert manager._greeting_phase is False
        assert len(scheduled) == 1

        await scheduled[0]

        assert calls == [
            "tools:True",  # notify_instruction passed
            "refs",
            "media:camera.entree:reolink",
        ]

    asyncio.run(_run())


def test_finish_initial_turn_startup_aborts_on_failed_tool_reconnect() -> None:
    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        calls: list[str] = []

        async def _fake_enable_tools(notify_instruction: str = "") -> bool:
            calls.append("tools")
            return False

        async def _fake_inject_refs() -> None:
            calls.append("refs")

        async def _fake_start_media(_camera_entity: str, _config: dict[str, Any]) -> None:
            calls.append("media")

        async def _fake_notify() -> None:
            calls.append("notify")

        manager._client = SimpleNamespace(
            connected=True,
            enable_deferred_tools_after_greeting=_fake_enable_tools,
            inject_pending_reference_images=_fake_inject_refs,
        )
        manager._start_session_media = _fake_start_media
        manager._post_greeting_notify = _fake_notify

        await manager._finish_initial_turn_startup(
            "camera.entree",
            {"audio_mode": "reolink"},
            True,
        )

        assert calls == ["tools"]

    asyncio.run(_run())


def test_async_start_session_uses_configured_fps_for_startup_log(monkeypatch: Any) -> None:
    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._active = False
        manager._starting = False
        manager._audio_handler = None
        manager._primary_camera_entity = ""
        manager._primary_go2rtc_stream = ""
        manager._primary_go2rtc_input = ""
        manager._primary_go2rtc_output = ""
        manager._primary_reolink_entry = ""
        manager.reolink_needs_setup = False
        manager._tool_router = None
        manager._vision_task = None
        manager._silence_task = None
        manager._notification_manager = SimpleNamespace(clear_session=lambda: None)
        manager._security = SimpleNamespace(start_session=lambda: None)
        manager._stop_unsubs = []
        manager._session_start_snapshot = None
        manager._transcript_history = []
        manager.entry = SimpleNamespace(entry_id="entry-1")
        manager.store = SimpleNamespace(camera_placements=[], managed_entities=[])

        async def _async_add_executor_job(func: Any, *args: Any) -> Any:
            return func(*args)

        manager.hass = SimpleNamespace(
            async_add_executor_job=_async_add_executor_job,
            bus=SimpleNamespace(async_fire=lambda *_args, **_kwargs: None),
        )
        manager._config = {
            CONF_API_KEY: "k",
            CONF_PROVIDER: PROVIDER_GEMINI,
            CONF_MODEL: "gemini-test-model",
            CONF_SYSTEM_PROMPT: "Speak Swiss German.",
            CONF_AUDIO_MODE: AUDIO_MODE_REOLINK,
            CONF_CAMERA_ENTITY: "camera.entree",
            CONF_VISION_FPS: 2.5,
        }

        async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
            return None

        call_order: list[str] = []

        async def _fake_create_client(
            _api_key: str,
            _model: str,
            _voice_prompt: str,
            _voice: str,
            _tools: list[Any],
            _reference_images: list[Any],
        ) -> Any:
            assert "Speak Swiss German." in _voice_prompt
            assert "dialect for every spoken turn" in _voice_prompt

            async def _connect(*, greeting_text: str) -> None:
                assert "language and dialect instructions in your system prompt" in greeting_text
                assert "in french" not in greeting_text.lower()
                call_order.append(f"connect:{greeting_text}")

            return SimpleNamespace(connect=_connect)

        async def _fake_start_reolink_audio(
            _config: dict[str, Any],
            skip_talk_monitor: bool = False,
            *,
            output_only: bool = False,
            input_only: bool = False,
        ) -> None:
            call_order.append(
                "audio:"
                f"output_only={output_only},input_only={input_only},skip_talk_monitor={skip_talk_monitor}"
            )

        monkeypatch.setattr(sm_module, "build_system_context", lambda *_args: "")
        monkeypatch.setattr(sm_module, "build_gemini_tools", lambda *_args: [])
        monkeypatch.setattr(sm_module, "build_openai_tools", lambda *_args: [])
        monkeypatch.setattr(tools_module, "render_camera_map_image", lambda *_args: None)

        manager._capture_memory_snapshot = _noop_async
        manager._get_reference_images = lambda: []
        manager._create_gemini_client = _fake_create_client
        manager._touch_audio_activity = lambda: None
        manager._schedule_session_timeout = lambda _timeout: None
        manager._register_stop_triggers = lambda: None
        manager._cleanup_after_end = _noop_async
        manager._resolve_camera_entity = lambda camera_entity: camera_entity
        manager._build_identity_context = lambda: ""
        manager._start_reolink_audio = _fake_start_reolink_audio

        await manager.async_start_session()

        assert manager._active is True
        assert manager._startup_media_pending is True
        assert manager._startup_media_camera_entity == "camera.entree"
        assert manager._starting is False
        assert call_order[0] == "audio:output_only=True,input_only=False,skip_talk_monitor=True"
        assert call_order[1].startswith("connect:[SYSTEM] A visitor just rang the doorbell.")

    asyncio.run(_run())


def test_start_session_media_enables_reolink_input_after_greeting() -> None:
    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._active = True
        manager._client = SimpleNamespace(connected=True)
        manager._vision_task = None
        manager._monitor_task = None

        calls: list[tuple[bool, bool]] = []

        async def _fake_start_reolink_audio_background(
            _config: dict[str, Any],
            *,
            output_only: bool = False,
            input_only: bool = False,
        ) -> None:
            calls.append((output_only, input_only))

        async def _fake_vision_loop(_camera_entity: str, _fps: float) -> None:
            return None

        async def _fake_monitor_loop() -> None:
            return None

        manager._start_reolink_audio_background = _fake_start_reolink_audio_background
        manager._vision_loop = _fake_vision_loop
        manager._proactive_monitor_loop = _fake_monitor_loop

        await manager._start_session_media(
            "camera.entree",
            {
                CONF_AUDIO_MODE: AUDIO_MODE_REOLINK,
                CONF_CAMERA_ENTITY: "camera.entree",
                CONF_VISION_FPS: 2.5,
            },
        )
        await asyncio.sleep(0)

        assert calls == [(False, True)]
        assert manager._vision_task is not None
        assert manager._monitor_task is not None

        if manager._vision_task and not manager._vision_task.done():
            await manager._vision_task
        if manager._monitor_task and not manager._monitor_task.done():
            await manager._monitor_task

    asyncio.run(_run())


def test_resolve_camera_entity_falls_back_to_managed_camera() -> None:
    manager = JeevesSessionManager.__new__(JeevesSessionManager)
    manager._config = {}
    manager._primary_camera_entity = ""
    manager.hass = SimpleNamespace(
        states=SimpleNamespace(
            get=lambda entity_id: SimpleNamespace(state="idle")
            if entity_id == "camera.entree"
            else None
        )
    )
    manager.store = SimpleNamespace(
        camera_placements=[
            SimpleNamespace(entity_id="camera.entree", is_doorbell=True),
        ],
        managed_entities=[
            SimpleNamespace(entity_id="camera.entree"),
        ],
    )

    assert manager._resolve_camera_entity("camera.missing") == "camera.entree"
    assert manager._config[CONF_CAMERA_ENTITY] == "camera.entree"


def test_resolve_camera_entity_prefers_managed_camera_over_unmanaged_state() -> None:
    manager = JeevesSessionManager.__new__(JeevesSessionManager)
    manager._config = {}
    manager._primary_camera_entity = ""
    manager.hass = SimpleNamespace(
        states=SimpleNamespace(
            get=lambda entity_id: SimpleNamespace(state="idle")
            if entity_id in {"camera.raw_reolink", "camera.entree"}
            else None
        )
    )
    manager.store = SimpleNamespace(
        camera_placements=[
            SimpleNamespace(entity_id="camera.entree", is_doorbell=True),
        ],
        managed_entities=[
            SimpleNamespace(entity_id="camera.entree"),
        ],
    )

    assert manager._resolve_camera_entity("camera.raw_reolink") == "camera.entree"
    assert manager._config[CONF_CAMERA_ENTITY] == "camera.entree"


def test_openai_recap_uses_voice_key_and_handles_legacy_text_model() -> None:
    from unittest.mock import AsyncMock, patch

    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._config = {
            "provider": "openai", "api_key": "voice-key", "tool_api_key": "unused",
            "text_model": "gemini-3.1-flash-lite",
        }
        manager._transcript_history = [{"role": "user", "text": "Delivery"}]
        with patch("openai.AsyncOpenAI") as factory:
            create = AsyncMock(return_value=SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content='{"summary":"Delivery"}'))
            ]))
            factory.return_value.__aenter__.return_value.chat.completions.create = create
            recap = await manager._generate_session_recap("visitor left", "cGhvdG8=")
            factory.assert_called_once_with(api_key="voice-key", base_url=None)
            assert recap["summary"] == "Delivery"
            kwargs = create.await_args.kwargs
            assert kwargs["model"] == "gpt-4.1-mini"
            content = kwargs["messages"][0]["content"]
            assert "user: Delivery" in content[0]["text"]
            assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,cGhvdG8="

    asyncio.run(_run())


def test_reolink_talk_packet_without_library_xml_header(monkeypatch: Any) -> None:
    import sys
    from unittest.mock import AsyncMock
    from xml.etree import ElementTree

    from custom_components.ha_doorbell_jeeves.reolink_audio import ReolinkAudioHandler

    util = SimpleNamespace(HEADER_MAGIC="f0debc0a", EncType=SimpleNamespace(BC="bc", AES="aes"))
    monkeypatch.setitem(sys.modules, "reolink_aio.baichuan", SimpleNamespace(util=util))
    send = AsyncMock()
    handler = ReolinkAudioHandler.__new__(ReolinkAudioHandler)
    handler._talk_baichuan = SimpleNamespace(
        _mess_id=0, _aes_encrypt=bytes, _connection=SimpleNamespace(send_without_wait=send)
    )
    handler._talk_enc_type = "aes"
    asyncio.run(handler._send_talk_binary(0, b"audio"))
    packet = send.await_args.args[0]
    assert int.from_bytes(packet[4:8], "little") == 202
    assert int.from_bytes(packet[8:12], "little") == len(packet) - 24
    offset = 24 + int.from_bytes(packet[20:24], "little")
    extension = ElementTree.fromstring(packet[24:offset])
    assert extension.findtext("binaryData") == "1"
    assert extension.findtext("channelId") == "0"
    assert packet[offset:] == b"audio"


def test_microphone_waits_for_speaker_playback_and_echo_tail(monkeypatch: Any) -> None:
    from unittest.mock import AsyncMock

    async def _run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._active = True
        manager._client = SimpleNamespace(
            model_generating=False, _tool_call_pending=False, send_microphone_audio=AsyncMock()
        )
        manager._audio_handler = SimpleNamespace(has_pending_audio=False)
        manager._ai_last_output_time = 0.0
        manager._config = {CONF_PROVIDER: PROVIDER_GEMINI}
        manager._echo_gate_hold_sec = 1.2
        manager._turn_end_time = 0.0
        chunks = iter([(10.0, True), (11.0, True), (11.5, False), (12.3, False)])
        now = 0.0

        async def next_chunk() -> bytes:
            nonlocal now
            now, manager._audio_handler.has_pending_audio = next(chunks)
            return str(now).encode()

        async def stop_after_forward(_data: bytes) -> None:
            manager._active = False

        monkeypatch.setattr(sm_module, "time", SimpleNamespace(time=lambda: now))
        manager._mic_queue = SimpleNamespace(get=next_chunk)
        manager._client.send_microphone_audio.side_effect = stop_after_forward
        await manager._mic_forward_loop()
        manager._client.send_microphone_audio.assert_awaited_once_with(b"12.3")

    asyncio.run(_run())


def test_takeover_monitor_uses_shared_camera_client_and_ignores_own_talk() -> None:
    from unittest.mock import AsyncMock

    from custom_components.ha_doorbell_jeeves.reolink_audio import ReolinkTalkMonitor

    async def _run() -> None:
        audio = SimpleNamespace(_talk_held=False, _talk_channel=2)
        first_poll = asyncio.Event()
        stopped = asyncio.Event()

        async def report_active(*args, **kwargs):
            if not first_poll.is_set():
                audio._talk_held = True  # Jeeves acquired talk during the request.
                first_poll.set()
            return [{"code": 0, "value": {"state": 1}}]

        async def on_takeover():
            await monitor.stop()  # Session teardown runs inside the monitor callback.
            stopped.set()

        api = SimpleNamespace(send=AsyncMock(side_effect=report_active))
        monitor = ReolinkTalkMonitor(api, audio, on_takeover, poll_interval=0.001)
        await monitor.start()
        await asyncio.wait_for(first_poll.wait(), 1)
        await asyncio.sleep(0.005)
        api.send.assert_awaited_once_with(
            [{"cmd": "GetTalkState", "action": 0, "param": {"channel": 2}}],
            expected_response_type="json",
        )
        assert not stopped.is_set()
        audio._talk_held = False
        await asyncio.wait_for(stopped.wait(), 1)
        assert not monitor.is_active

    asyncio.run(_run())


def test_adpcm_block_starts_with_its_own_sample_after_nonzero_predictor() -> None:
    import struct

    from custom_components.ha_doorbell_jeeves.reolink_audio import ReolinkAudioHandler

    audio = ReolinkAudioHandler.__new__(ReolinkAudioHandler)
    pcm = struct.pack("<5h", 900, 910, 920, 930, 940)
    block, _, _ = audio._encode_ima_adpcm(pcm, 6, 800, 4)
    assert len(block) == 6
    assert struct.unpack_from("<h", block)[0] == 900


def test_openai_forwards_mic_after_playback_even_during_silent_turn(monkeypatch: Any) -> None:
    from unittest.mock import AsyncMock

    async def run() -> None:
        manager = JeevesSessionManager.__new__(JeevesSessionManager)
        manager._config = {CONF_PROVIDER: "openai", CONF_AUDIO_MODE: AUDIO_MODE_REOLINK}
        manager._echo_gate_hold_sec = 1.2
        manager._ai_last_output_time = 0.0
        manager._turn_end_time = 10.0
        manager._active = True
        manager._audio_handler = SimpleNamespace(has_pending_audio=True)
        samples = iter([(10.0, True), (10.2, False), (10.5, False)])
        now = 0.0

        async def next_chunk() -> bytes:
            nonlocal now
            now, manager._audio_handler.has_pending_audio = next(samples)
            return str(now).encode()

        async def stop_after_forward(_data: bytes) -> None:
            manager._active = False

        send = AsyncMock(side_effect=stop_after_forward)
        manager._client = SimpleNamespace(
            model_generating=True, _tool_call_pending=False, send_microphone_audio=send
        )
        manager._mic_queue = SimpleNamespace(get=next_chunk)
        monkeypatch.setattr(sm_module, "time", SimpleNamespace(time=lambda: now))
        await manager._mic_forward_loop()
        send.assert_awaited_once_with(b"10.5")

    asyncio.run(run())
