from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

from .config import DemoConfig
from .models import SpeechMessage, SpeechPriority


class SpeechBackend(Protocol):
    async def speak(self, text: str) -> None:
        ...


@dataclass
class ConsoleSpeechBackend:
    config: DemoConfig

    async def speak(self, text: str) -> None:
        print(f"[播报] {text}", flush=True)
        duration = max(
            self.config.min_speech_seconds,
            len(text) * self.config.speech_seconds_per_char,
        )
        await asyncio.sleep(duration)


class SpeechService:
    def __init__(self, backend: SpeechBackend, queue_size: int = 50) -> None:
        self.backend = backend
        self.queue: asyncio.PriorityQueue[tuple[int, int, SpeechMessage]] = asyncio.PriorityQueue(
            maxsize=queue_size
        )
        self._counter = 0
        self._current_task: asyncio.Task[None] | None = None
        self._current_priority = SpeechPriority.STATUS
        self._last_text = ""

    @property
    def last_text(self) -> str:
        return self._last_text

    async def say(self, message: SpeechMessage) -> None:
        if (
            message.interrupt
            and self._current_task is not None
            and not self._current_task.done()
            and message.priority > self._current_priority
        ):
            self._current_task.cancel()
        self._counter += 1
        await self.queue.put((-int(message.priority), self._counter, message))

    async def run(self) -> None:
        while True:
            _, _, message = await self.queue.get()
            self._current_priority = message.priority
            self._current_task = asyncio.create_task(self.backend.speak(message.text))
            try:
                await self._current_task
                self._last_text = message.text
            except asyncio.CancelledError:
                if asyncio.current_task() and asyncio.current_task().cancelling():
                    if self._current_task and not self._current_task.done():
                        self._current_task.cancel()
                    raise
                pass
            finally:
                self.queue.task_done()
                self._current_task = None
                self._current_priority = SpeechPriority.STATUS
