from __future__ import annotations

import asyncio

from .config import DemoConfig
from .models import CommandType, VoiceCommand


class VoiceService:
    def __init__(self, config: DemoConfig | None = None) -> None:
        self.config = config or DemoConfig()

    def parse(self, text: str) -> VoiceCommand:
        cleaned = text.strip()
        if not cleaned:
            return VoiceCommand(CommandType.IGNORED, text)

        heard_wake_word = any(word in cleaned for word in self.config.wake_words)
        if not heard_wake_word:
            return VoiceCommand(CommandType.IGNORED, text)

        command_text = cleaned
        for word in self.config.wake_words:
            command_text = command_text.replace(word, "")
        command_text = command_text.strip(" ，,。？?")

        if any(keyword in command_text for keyword in ("前面安全吗", "安全吗", "前方情况", "前面有什么")):
            return VoiceCommand(CommandType.SAFETY_QUERY, text)
        if any(keyword in command_text for keyword in ("停止导航", "取消导航", "停下导航")):
            return VoiceCommand(CommandType.STOP_NAVIGATION, text)
        if any(keyword in command_text for keyword in ("再说一遍", "重复", "刚才说什么")):
            return VoiceCommand(CommandType.REPEAT, text)
        for prefix in ("带我去", "导航到", "去"):
            if prefix in command_text:
                destination = command_text.split(prefix, 1)[1].strip(" ，,。？?")
                if destination:
                    return VoiceCommand(CommandType.START_NAVIGATION, text, destination)
        if command_text:
            return VoiceCommand(CommandType.AI_QUESTION, text)
        return VoiceCommand(CommandType.IGNORED, text)


async def console_commands(voice: VoiceService, output: asyncio.Queue[VoiceCommand]) -> None:
    print("请输入语音文本，示例：小导小导 前面安全吗", flush=True)
    while True:
        text = await asyncio.to_thread(input, "> ")
        await output.put(voice.parse(text))
