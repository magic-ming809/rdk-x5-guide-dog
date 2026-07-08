from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from time import monotonic


class Direction(str, Enum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    SAFE = "safe"
    CAUTION = "caution"
    DANGER = "danger"


class SpeechPriority(IntEnum):
    STATUS = 10
    AI = 20
    NAVIGATION = 30
    DANGER = 100


class CommandType(str, Enum):
    SAFETY_QUERY = "safety_query"
    START_NAVIGATION = "start_navigation"
    STOP_NAVIGATION = "stop_navigation"
    REPEAT = "repeat"
    AI_QUESTION = "ai_question"
    IGNORED = "ignored"


@dataclass(frozen=True)
class Detection:
    label: str
    direction: Direction
    confidence: float = 1.0
    distance_m: float | None = None


@dataclass(frozen=True)
class VisionFrame:
    detections: tuple[Detection, ...]
    timestamp: float

    @classmethod
    def now(cls, detections: list[Detection] | tuple[Detection, ...]) -> "VisionFrame":
        return cls(tuple(detections), monotonic())


@dataclass(frozen=True)
class SafetyAssessment:
    level: RiskLevel
    message: str
    detections: tuple[Detection, ...]
    timestamp: float


@dataclass(frozen=True)
class VoiceCommand:
    type: CommandType
    text: str
    destination: str | None = None


@dataclass(frozen=True)
class SpeechMessage:
    text: str
    priority: SpeechPriority
    interrupt: bool = False
