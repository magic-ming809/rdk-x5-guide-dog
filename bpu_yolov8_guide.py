from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np

from bpu_safety_speaker import (
    CachedSpeaker,
    DANGER_LABELS,
    DetectionInfo,
    choose_safety_event,
    direction_from_rect,
)

SCRIPT_VERSION = "1.1.0-temporal-filter"

COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


class TemporalSafetyFilter:
    """Confirm hazards across frames and hold them through short dropouts."""

    def __init__(
        self,
        window_frames: int = 5,
        confirm_frames: int = 3,
        clear_frames: int = 5,
    ) -> None:
        self.history: deque[tuple | None] = deque(maxlen=window_frames)
        self.occupancy_history: deque[tuple[float, float, float]] = deque(
            maxlen=window_frames
        )
        self.confirm_frames = confirm_frames
        self.clear_frames = clear_frames
        self.empty_frames = 0
        self.stable_key: tuple | None = None
        self.stable_event = None
        self.stable_detections: list[DetectionInfo] = []

    @staticmethod
    def event_key(event: object | None) -> tuple | None:
        if event is None:
            return None
        detection = event.detection
        severity = "danger" if event.priority >= 100 else "caution"
        return severity, detection.label, detection.direction

    def update(
        self,
        event: object | None,
        detections: list[DetectionInfo],
        occupancy: tuple[float, float, float],
    ) -> tuple[object | None, list[DetectionInfo], tuple[float, float, float]]:
        key = self.event_key(event)
        self.history.append(key)
        self.occupancy_history.append(occupancy)

        if key is None:
            self.empty_frames += 1
        else:
            self.empty_frames = 0
            counts = Counter(item for item in self.history if item is not None)
            winner, count = counts.most_common(1)[0]
            if count >= self.confirm_frames and winner == key:
                self.stable_key = key
                self.stable_event = event
                self.stable_detections = list(detections)

        if self.empty_frames >= self.clear_frames:
            self.stable_key = None
            self.stable_event = None
            self.stable_detections = []

        smoothed = tuple(
            statistics.median(values)
            for values in zip(*self.occupancy_history)
        )
        return self.stable_event, self.stable_detections, smoothed


def read_exact(stream: object, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("camera stream ended")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def open_camera(device: str, width: int, height: int) -> subprocess.Popen[bytes]:
    command = [
        "v4l2-ctl",
        "-d",
        device,
        f"--set-fmt-video=width={width},height={height},pixelformat=NV12",
        "--stream-mmap",
        "--stream-count=0",
        "--stream-to=-",
    ]
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=width * height * 3,
    )


def raw_nv12_to_bgr(raw: bytes, width: int, height: int) -> np.ndarray:
    expected_size = width * height * 3 // 2
    if len(raw) != expected_size:
        raise ValueError(f"invalid NV12 frame: {len(raw)} bytes, expected {expected_size}")
    nv12 = np.frombuffer(raw, dtype=np.uint8).reshape(height * 3 // 2, width)
    return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)


def to_safety_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    image_width: int,
    image_height: int,
) -> list[DetectionInfo]:
    detections: list[DetectionInfo] = []
    image_area = max(image_width * image_height, 1)
    for box, score, class_id in zip(boxes, scores, class_ids):
        class_index = int(class_id)
        if not 0 <= class_index < len(COCO_LABELS):
            continue
        label = COCO_LABELS[class_index]
        if label not in DANGER_LABELS:
            continue
        x1, y1, x2, y2 = (int(value) for value in box)
        x1 = max(0, min(x1, image_width - 1))
        y1 = max(0, min(y1, image_height - 1))
        x2 = max(x1 + 1, min(x2, image_width))
        y2 = max(y1 + 1, min(y2, image_height))
        width = x2 - x1
        height = y2 - y1
        detections.append(
            DetectionInfo(
                label=label,
                label_zh=DANGER_LABELS[label],
                direction=direction_from_rect(x1, width, image_width),
                confidence=float(score),
                area_ratio=(width * height) / image_area,
                x_offset=x1,
                y_offset=y1,
                width=width,
                height=height,
            )
        )
    return detections


def draw_detections(image: np.ndarray, detections: list[DetectionInfo]) -> None:
    for detection in detections:
        x1 = detection.x_offset
        y1 = detection.y_offset
        x2 = x1 + detection.width
        y2 = y1 + detection.height
        color = (0, 0, 255) if detection.direction == "正前方" else (0, 200, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        caption = f"{detection.label} {detection.confidence:.2f} {detection.direction}"
        cv2.putText(
            image,
            caption,
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )


def horizontal_zone_occupancy(
    detections: list[DetectionInfo],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float]:
    zone_width = image_width / 3
    zone_area = max(zone_width * image_height, 1.0)
    occupancy = [0.0, 0.0, 0.0]
    for detection in detections:
        box_left = detection.x_offset
        box_right = detection.x_offset + detection.width
        for zone_index in range(3):
            zone_left = zone_index * zone_width
            zone_right = (zone_index + 1) * zone_width
            overlap_width = max(
                0.0,
                min(box_right, zone_right) - max(box_left, zone_left),
            )
            occupancy[zone_index] += overlap_width * detection.height / zone_area
    return tuple(min(value, 1.0) for value in occupancy)


def choose_detour_guidance(
    detections: list[DetectionInfo],
    image_width: int,
    image_height: int,
    blocked_ratio: float,
    preferred_side: str,
) -> tuple[str, tuple[float, float, float]]:
    occupancy = horizontal_zone_occupancy(detections, image_width, image_height)
    left, _, right = occupancy
    if left >= blocked_ratio and right >= blocked_ratio:
        return "左右两侧都有障碍，请原地等待", occupancy
    if abs(left - right) < 0.05:
        chosen_side = preferred_side
    else:
        chosen_side = "left" if left < right else "right"
    if chosen_side == "left":
        return "左侧相对空闲，请确认后向左移动", occupancy
    return "右侧相对空闲，请确认后向右移动", occupancy


def guidance_from_occupancy(
    occupancy: tuple[float, float, float],
    blocked_ratio: float,
    preferred_side: str,
) -> str:
    left, _, right = occupancy
    if left >= blocked_ratio and right >= blocked_ratio:
        return "左右两侧都有障碍，请原地等待"
    if abs(left - right) < 0.05:
        chosen_side = preferred_side
    else:
        chosen_side = "left" if left < right else "right"
    if chosen_side == "left":
        return "左侧相对空闲，请确认后向左移动"
    return "右侧相对空闲，请确认后向右移动"


def write_guide_state(
    path: Path,
    detections: list[DetectionInfo],
    event_text: str,
    occupancy: tuple[float, float, float],
) -> None:
    objects = [
        {
            "label": item.label,
            "label_zh": item.label_zh,
            "direction": item.direction,
            "confidence": round(item.confidence, 3),
            "area_ratio": round(item.area_ratio, 3),
        }
        for item in detections
    ]
    state = {
        "timestamp": time.time(),
        "safe": not bool(event_text),
        "message": event_text or "前方暂时安全",
        "objects": objects,
        "occupancy": {
            "left": round(occupancy[0], 3),
            "center": round(occupancy[1], 3),
            "right": round(occupancy[2], 3),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(state, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def build_model(runtime_dir: Path, model_path: str, score_threshold: float) -> object:
    runtime_dir = runtime_dir.resolve()
    try:
        model_zoo_dir = runtime_dir.parents[4]
    except IndexError as exc:
        raise ValueError(f"invalid Model Zoo runtime path: {runtime_dir}") from exc
    sys.path.insert(0, str(model_zoo_dir))
    sys.path.insert(0, str(runtime_dir))
    from ultralytics_yolo_det import UltralyticsYOLODetect, UltralyticsYOLODetectConfig

    config = UltralyticsYOLODetectConfig(
        model_path=model_path,
        classes_num=80,
        score_thres=score_threshold,
        nms_thres=0.7,
        reg=16,
        resize_type=0,
        strides=[8, 16, 32],
    )
    model = UltralyticsYOLODetect(config)
    model.set_scheduling_params(priority=100, bpu_cores=[0])
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Direct /dev/video8 to BPU YOLO safety loop.")
    parser.add_argument("--device", default="/dev/video8")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument(
        "--model",
        default="/opt/hobot/model/x5/basic/yolov8_640x640_nv12.bin",
    )
    parser.add_argument(
        "--runtime-dir",
        default=(
            "/root/rdk_bpu_yolo/rdk_model_zoo/samples/vision/"
            "ultralytics_yolo/runtime/python"
        ),
    )
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--danger-area-ratio", type=float, default=0.18)
    parser.add_argument("--caution-area-ratio", type=float, default=0.08)
    parser.add_argument("--side-blocked-ratio", type=float, default=0.35)
    parser.add_argument("--preferred-side", choices=("left", "right"), default="right")
    parser.add_argument("--repeat-seconds", type=float, default=2.0)
    parser.add_argument("--temporal-window", type=int, default=5)
    parser.add_argument("--confirm-frames", type=int, default=3)
    parser.add_argument("--clear-frames", type=int, default=5)
    parser.add_argument("--preview-jpg", default="/tmp/direct_bpu_latest.jpg")
    parser.add_argument("--preview-interval", type=float, default=0.25)
    parser.add_argument("--state-json", default="/tmp/guide_dog_state.json")
    parser.add_argument("--audio-device", default="plughw:1,0")
    parser.add_argument("--cache-dir", default="/root/rdk_bpu_yolo/assets/audio_cache")
    parser.add_argument("--tts-voice", default="zh-CN-XiaoxiaoNeural")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-speech", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    frame_size = args.width * args.height * 3 // 2
    model = build_model(Path(args.runtime_dir), args.model, args.score_threshold)
    temporal_filter = TemporalSafetyFilter(
        window_frames=max(3, args.temporal_window),
        confirm_frames=max(1, args.confirm_frames),
        clear_frames=max(1, args.clear_frames),
    )

    speaker: CachedSpeaker | None = None
    if not args.no_speech:
        speaker = CachedSpeaker(
            audio_device=args.audio_device,
            cache_dir=Path(args.cache_dir),
            tts_voice=args.tts_voice,
            volume=0.8,
            dry_run=args.dry_run,
        )
        speaker.start()

    camera = open_camera(args.device, args.width, args.height)
    if camera.stdout is None:
        raise SystemExit("failed to open camera stream")

    last_event_text = ""
    last_event_time = 0.0
    last_preview_time = 0.0
    frame_count = 0
    started_at = time.monotonic()
    print(f"BPU YOLO导盲服务（{SCRIPT_VERSION}）")
    print(f"Camera: {args.device}, NV12 {args.width}x{args.height}")
    print(f"Model: {args.model}")
    print(f"Preview: {args.preview_jpg}")

    try:
        while True:
            raw = read_exact(camera.stdout, frame_size)
            image = raw_nv12_to_bgr(raw, args.width, args.height)
            boxes, scores, class_ids = model.predict(image)
            detections = to_safety_detections(
                boxes,
                scores,
                class_ids,
                args.width,
                args.height,
            )
            event = choose_safety_event(
                detections,
                args.danger_area_ratio,
                args.caution_area_ratio,
            )

            now = time.monotonic()
            raw_occupancy = horizontal_zone_occupancy(
                detections,
                args.width,
                args.height,
            )
            event, stable_detections, occupancy = temporal_filter.update(
                event,
                detections,
                raw_occupancy,
            )
            event_text = event.text if event else ""
            if event and event.priority >= 100:
                guidance = guidance_from_occupancy(
                    occupancy,
                    args.side_blocked_ratio,
                    args.preferred_side,
                )
                event_text = f"{event.text}。{guidance}"
            write_guide_state(
                Path(args.state_json),
                stable_detections if event else [],
                event_text,
                occupancy,
            )
            if event and (
                event_text != last_event_text
                or now - last_event_time >= args.repeat_seconds
            ):
                zone_text = ""
                zone_text = (
                    f", zones=left:{occupancy[0]:.2f}/"
                    f"center:{occupancy[1]:.2f}/right:{occupancy[2]:.2f}"
                )
                print(
                    f"[ALERT] {event_text} "
                    f"(confidence={event.detection.confidence:.2f}, "
                    f"area={event.detection.area_ratio:.3f}{zone_text})",
                    flush=True,
                )
                if speaker:
                    speaker.say(event.priority, event_text)
                last_event_text = event_text
                last_event_time = now

            if now - last_preview_time >= args.preview_interval:
                preview = image.copy()
                draw_detections(preview, detections)
                cv2.imwrite(args.preview_jpg, preview)
                last_preview_time = now

            frame_count += 1
            if frame_count % 30 == 0:
                fps = frame_count / max(now - started_at, 0.001)
                labels = ", ".join(
                    f"{item.label}/{item.direction}/{item.confidence:.2f}"
                    for item in detections
                )
                print(f"[STATUS] fps={fps:.1f}, objects={labels or 'none'}", flush=True)
    except (KeyboardInterrupt, EOFError):
        print("Stopping...")
    finally:
        camera.terminate()
        try:
            camera.wait(timeout=2)
        except subprocess.TimeoutExpired:
            camera.kill()
        if speaker:
            speaker.stop()


if __name__ == "__main__":
    main()
