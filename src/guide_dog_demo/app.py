from __future__ import annotations

import asyncio
from contextlib import suppress

from .ai_nav import AiAssistant, PresetNavigator
from .config import DemoConfig
from .models import CommandType, RiskLevel, SpeechMessage, SpeechPriority, VoiceCommand
from .safety import SafetyService
from .speech import ConsoleSpeechBackend, SpeechService
from .vision import ScriptedVisionSource
from .voice import VoiceService, console_commands


class GuideDogApp:
    def __init__(self, config: DemoConfig | None = None) -> None:
        self.config = config or DemoConfig()
        self.safety = SafetyService(self.config)
        self.speech = SpeechService(ConsoleSpeechBackend(self.config))
        self.voice = VoiceService(self.config)
        self.navigator = PresetNavigator()
        self.ai = AiAssistant()
        self.commands: asyncio.Queue[VoiceCommand] = asyncio.Queue()
        self._nav_task: asyncio.Task[None] | None = None

    async def run_scripted(self, duration_s: float = 10.0) -> None:
        tasks = [
            asyncio.create_task(self.speech.run()),
            asyncio.create_task(self._run_vision()),
            asyncio.create_task(self._run_commands()),
            asyncio.create_task(self._script_commands()),
        ]
        try:
            await asyncio.sleep(duration_s)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run_console(self) -> None:
        tasks = [
            asyncio.create_task(self.speech.run()),
            asyncio.create_task(self._run_vision()),
            asyncio.create_task(self._run_commands()),
            asyncio.create_task(console_commands(self.voice, self.commands)),
        ]
        await asyncio.gather(*tasks)

    async def _run_vision(self) -> None:
        source = ScriptedVisionSource()
        async for frame in source.frames_forever():
            assessment = self.safety.assess(frame)
            if self.safety.should_announce(assessment):
                priority = (
                    SpeechPriority.DANGER
                    if assessment.level == RiskLevel.DANGER
                    else SpeechPriority.STATUS
                )
                await self.speech.say(
                    SpeechMessage(
                        assessment.message,
                        priority,
                        interrupt=assessment.level == RiskLevel.DANGER,
                    )
                )

    async def _run_commands(self) -> None:
        while True:
            command = await self.commands.get()
            try:
                await self._handle_command(command)
            finally:
                self.commands.task_done()

    async def _handle_command(self, command: VoiceCommand) -> None:
        if command.type == CommandType.IGNORED:
            return
        if command.type == CommandType.SAFETY_QUERY:
            await self.speech.say(SpeechMessage(self.safety.latest.message, SpeechPriority.STATUS))
            return
        if command.type == CommandType.REPEAT:
            await self.speech.say(SpeechMessage(self.speech.last_text or "我还没有播报内容", SpeechPriority.STATUS))
            return
        if command.type == CommandType.STOP_NAVIGATION:
            self.navigator.stop()
            if self._nav_task:
                self._nav_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._nav_task
            await self.speech.say(SpeechMessage("已停止导航", SpeechPriority.NAVIGATION))
            return
        if command.type == CommandType.START_NAVIGATION and command.destination:
            self.navigator.stop()
            if self._nav_task:
                self._nav_task.cancel()
            self._nav_task = asyncio.create_task(self._run_navigation(command.destination))
            return
        if command.type == CommandType.AI_QUESTION:
            answer = await self.ai.answer(command.text)
            await self.speech.say(SpeechMessage(answer, SpeechPriority.AI))

    async def _run_navigation(self, destination: str) -> None:
        await self.speech.say(SpeechMessage("正在查询路线", SpeechPriority.NAVIGATION))
        async for step in self.navigator.steps(destination):
            await self.speech.say(SpeechMessage(step, SpeechPriority.NAVIGATION))

    async def _script_commands(self) -> None:
        await asyncio.sleep(0.5)
        await self.commands.put(self.voice.parse("小导小导 前面安全吗"))
        await asyncio.sleep(1.0)
        await self.commands.put(self.voice.parse("小导小导 带我去出口"))
        await asyncio.sleep(4.5)
        await self.commands.put(self.voice.parse("小导小导 你是谁"))
