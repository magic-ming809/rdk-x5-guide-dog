from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DemoConfig:
    wake_words: tuple[str, ...] = ("小导小导", "小度小度", "导盲犬")
    center_danger_labels: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "person",
                "car",
                "bicycle",
                "motorbike",
                "chair",
                "couch",
                "pillar",
                "box",
                "potted plant",
                "stairs",
                "door",
            }
        )
    )
    caution_labels: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "person",
                "car",
                "bicycle",
                "motorbike",
                "chair",
                "couch",
                "pillar",
                "box",
                "potted plant",
                "stairs",
                "door",
                "traffic_light",
                "crosswalk",
            }
        )
    )
    safety_repeat_s: float = 2.0
    safe_after_clear_frames: int = 3
    speech_seconds_per_char: float = 0.06
    min_speech_seconds: float = 0.25
