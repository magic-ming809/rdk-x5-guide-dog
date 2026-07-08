from __future__ import annotations

from time import monotonic

from .config import DemoConfig
from .models import Detection, Direction, RiskLevel, SafetyAssessment, VisionFrame

ZH_LABELS = {
    "person": "人",
    "car": "车辆",
    "bicycle": "自行车",
    "motorbike": "电动车",
    "chair": "椅子",
    "couch": "沙发",
    "pillar": "柱子",
    "box": "箱子",
    "potted plant": "盆栽",
    "stairs": "台阶",
    "door": "门",
    "traffic_light": "红绿灯",
    "crosswalk": "斑马线",
}

ZH_DIRECTIONS = {
    Direction.LEFT: "左前方",
    Direction.CENTER: "正前方",
    Direction.RIGHT: "右前方",
    Direction.UNKNOWN: "前方",
}


class SafetyService:
    def __init__(self, config: DemoConfig | None = None) -> None:
        self.config = config or DemoConfig()
        self._clear_frames = 0
        self._last_message = ""
        self._last_spoken_at = 0.0
        self.latest = SafetyAssessment(RiskLevel.SAFE, "前方安全", (), monotonic())

    def assess(self, frame: VisionFrame) -> SafetyAssessment:
        center_dangers = [
            detection
            for detection in frame.detections
            if detection.direction == Direction.CENTER
            and detection.label in self.config.center_danger_labels
        ]
        if center_dangers:
            self._clear_frames = 0
            detection = max(center_dangers, key=lambda item: item.confidence)
            assessment = SafetyAssessment(
                RiskLevel.DANGER,
                f"正前方有{self._label_zh(detection)}，请停下",
                frame.detections,
                frame.timestamp,
            )
            self.latest = assessment
            return assessment

        side_cautions = [
            detection
            for detection in frame.detections
            if detection.label in self.config.caution_labels
            and detection.direction in {Direction.LEFT, Direction.RIGHT}
        ]
        if side_cautions:
            self._clear_frames = 0
            detection = max(side_cautions, key=lambda item: item.confidence)
            assessment = SafetyAssessment(
                RiskLevel.CAUTION,
                f"{ZH_DIRECTIONS[detection.direction]}有{self._label_zh(detection)}",
                frame.detections,
                frame.timestamp,
            )
            self.latest = assessment
            return assessment

        self._clear_frames += 1
        if self._clear_frames >= self.config.safe_after_clear_frames:
            self.latest = SafetyAssessment(RiskLevel.SAFE, "前方安全", (), frame.timestamp)
        return self.latest

    def should_announce(self, assessment: SafetyAssessment, now: float | None = None) -> bool:
        now = monotonic() if now is None else now
        if assessment.level == RiskLevel.DANGER:
            if (
                assessment.message != self._last_message
                or now - self._last_spoken_at >= self.config.safety_repeat_s
            ):
                return self._accept_announcement(assessment.message, now)
            return False
        if assessment.message != self._last_message:
            return self._accept_announcement(assessment.message, now)
        if now - self._last_spoken_at >= self.config.safety_repeat_s:
            return self._accept_announcement(assessment.message, now)
        return False

    def _accept_announcement(self, message: str, now: float) -> bool:
        self._last_message = message
        self._last_spoken_at = now
        return True

    @staticmethod
    def _label_zh(detection: Detection) -> str:
        return ZH_LABELS.get(detection.label, "障碍")
