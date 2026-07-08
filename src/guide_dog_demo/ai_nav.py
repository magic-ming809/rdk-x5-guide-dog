from __future__ import annotations

import asyncio


class PresetNavigator:
    def __init__(self) -> None:
        self.routes = {
            "出口": ("向前走五米", "注意右转", "继续向前走三米", "出口在你的正前方"),
            "教室": ("向前走十米", "在走廊尽头左转", "第二个门是教室"),
            "图书馆": ("从当前位置向前走", "到路口后右转", "沿主路继续前进"),
        }
        self._active = False

    def route_for(self, destination: str) -> tuple[str, ...]:
        return self.routes.get(destination, (f"正在查询到{destination}的路线", "暂无精准定位，请使用预设路线演示"))

    async def steps(self, destination: str):
        self._active = True
        for step in self.route_for(destination):
            if not self._active:
                break
            yield step
            await asyncio.sleep(1.0)

    def stop(self) -> None:
        self._active = False


class AiAssistant:
    async def answer(self, question: str) -> str:
        await asyncio.sleep(0.2)
        return (
            "我是导盲助手。现在比赛版会优先保护行走安全，"
            "AI 问答和地图查询会让位给危险提醒。"
        )
