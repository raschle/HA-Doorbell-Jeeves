"""Abstract base for real-time AI streaming clients."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any


class BaseRealtimeClient(ABC):
    """Protocol for real-time audio/vision streaming clients."""

    @property
    def model_generating(self) -> bool:
        """Return True if the model is currently generating a response."""
        return False

    @property
    @abstractmethod
    def connected(self) -> bool:
        """Return True if the session is active."""

    @property
    @abstractmethod
    def conversation_summary(self) -> str:
        """Return a summary of the conversation so far."""

    @abstractmethod
    async def connect(self, greeting_text: str = "") -> None:
        """Establish the real-time session and optionally request a spoken greeting."""

    @abstractmethod
    async def enable_deferred_tools_after_greeting(self, notify_instruction: str = "") -> bool:
        """Enable post-greeting tool calls and optionally request a notification."""

    @abstractmethod
    async def inject_pending_reference_images(self) -> None:
        """Send reference images deferred during the greeting."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Gracefully close the session."""

    @abstractmethod
    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Send raw PCM audio into the session."""

    async def send_microphone_audio(self, pcm_bytes: bytes) -> None:
        """Forward the Reolink microphone stream (16 kHz mono PCM16)."""
        await self.send_audio(pcm_bytes)

    @abstractmethod
    async def send_image(self, image_base64: str, mime_type: str = "image/jpeg") -> None:
        """Inject an image frame into the session."""

    @abstractmethod
    async def inject_context(
        self,
        text: str,
        image_base64: str | None = None,
        mime_type: str = "image/jpeg",
        turn_complete: bool = True,
        monitor: bool = False,
    ) -> None:
        """Inject a text context message into the session (for tool results in dual-model mode)."""

    async def request_recap(self, outcome: str, timeout: float = 8.0) -> dict[str, str] | None:
        """Request a session recap from the live model before disconnecting.

        Default implementation returns None (not supported). Override in clients
        that support text output from the live session.
        """
        return None
