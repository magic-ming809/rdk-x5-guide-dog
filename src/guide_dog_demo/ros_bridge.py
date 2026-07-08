from __future__ import annotations

from dataclasses import dataclass

from .models import Detection, Direction, VisionFrame
from .safety import SafetyService


@dataclass(frozen=True)
class ImageSize:
    width: int = 640
    height: int = 640


def direction_from_rect(x_offset: int, width: int, image_width: int) -> Direction:
    center_x = x_offset + width / 2
    left_boundary = image_width / 3
    right_boundary = image_width * 2 / 3
    if center_x < left_boundary:
        return Direction.LEFT
    if center_x > right_boundary:
        return Direction.RIGHT
    return Direction.CENTER


def detections_from_perception_targets(message: object, image_size: ImageSize) -> list[Detection]:
    detections: list[Detection] = []
    for target in getattr(message, "targets", []):
        for roi in getattr(target, "rois", []):
            rect = getattr(roi, "rect", None)
            if rect is None:
                continue
            label = str(getattr(roi, "type", "")).strip()
            if not label:
                continue
            confidence = float(getattr(roi, "confidence", 0.0))
            x_offset = int(getattr(rect, "x_offset", 0))
            width = int(getattr(rect, "width", 0))
            direction = direction_from_rect(x_offset, width, image_size.width)
            detections.append(Detection(label, direction, confidence))
    return detections


def run_ros_detection_bridge(
    topic: str = "/hobot_dnn_detection",
    image_width: int = 640,
    image_height: int = 640,
) -> None:
    try:
        import rclpy
        from ai_msgs.msg import PerceptionTargets
    except ImportError as exc:
        raise SystemExit(
            "ROS2 bridge requires rclpy and ai_msgs on the RDK board. "
            "Run: source /opt/tros/humble/setup.bash"
        ) from exc

    from rclpy.node import Node

    class GuideDogDetectionNode(Node):
        def __init__(self) -> None:
            super().__init__("guide_dog_detection_bridge")
            self.image_size = ImageSize(image_width, image_height)
            self.safety = SafetyService()
            self.create_subscription(PerceptionTargets, topic, self.on_detection, 10)
            self.get_logger().info(f"Listening to {topic}")

        def on_detection(self, message: object) -> None:
            detections = detections_from_perception_targets(message, self.image_size)
            assessment = self.safety.assess(VisionFrame.now(detections))
            if self.safety.should_announce(assessment):
                labels = ", ".join(
                    f"{item.label}:{item.direction.value}:{item.confidence:.2f}"
                    for item in detections
                )
                self.get_logger().warn(f"{assessment.message} | {labels}")
                print(f"[播报] {assessment.message}", flush=True)

    rclpy.init()
    node = GuideDogDetectionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
