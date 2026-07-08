from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from .models import Detection, Direction, VisionFrame


class ScriptedVisionSource:
    """Competition-demo source until the RDK camera and BPU detector are wired in."""

    def __init__(self, interval_s: float = 0.35) -> None:
        self.interval_s = interval_s
        self.frames = (
            (),
            (),
            (),
            (Detection("person", Direction.LEFT, 0.82),),
            (Detection("box", Direction.CENTER, 0.91),),
            (Detection("box", Direction.CENTER, 0.93),),
            (),
            (),
            (),
        )

    async def frames_forever(self) -> AsyncIterator[VisionFrame]:
        while True:
            for detections in self.frames:
                await asyncio.sleep(self.interval_s)
                yield VisionFrame.now(detections)


class RdkVisionSource:
    """Placeholder for the real MIPI camera + YOLO/BPU pipeline."""

    async def frames_forever(self) -> AsyncIterator[VisionFrame]:
        raise NotImplementedError(
            "请在这里接入 RDK X5 MIPI 摄像头、YOLO 模型转换后的 BPU 推理和后处理。"
        )
