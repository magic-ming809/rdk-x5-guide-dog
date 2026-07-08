from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import subprocess
import threading
import time


DANGER_LABELS = {
    "person": "行人",
    "bicycle": "自行车",
    "car": "汽车",
    "motorcycle": "摩托车",
    "motorbike": "摩托车",
    "bus": "公交车",
    "train": "火车",
    "truck": "卡车",
    "boat": "船",
    "traffic light": "红绿灯",
    "fire hydrant": "消防栓",
    "stop sign": "停止标志",
    "parking meter": "停车计时器",
    "bench": "长椅",
    "dog": "狗",
    "cat": "猫",
    "horse": "马",
    "cow": "牛",
    "sheep": "羊",
    "bear": "大型动物",
    "elephant": "大型动物",
    "backpack": "背包",
    "handbag": "手提包",
    "suitcase": "箱子",
    "sports ball": "球",
    "skateboard": "滑板",
    "bottle": "瓶子",
    "cup": "杯子",
    "chair": "椅子",
    "couch": "沙发",
    "potted plant": "盆栽",
    "bed": "床",
    "dining table": "桌子",
    "toilet": "坐便器",
    "tv": "电视",
    "laptop": "电脑",
    "microwave": "微波炉",
    "oven": "烤箱",
    "refrigerator": "冰箱",
    "book": "书",
    "vase": "花瓶",
}


@dataclass(frozen=True)
class DetectionInfo:
    label: str
    label_zh: str
    direction: str
    confidence: float
    area_ratio: float
    x_offset: int
    y_offset: int
    width: int
    height: int


@dataclass(frozen=True)
class SafetyEvent:
    priority: int
    text: str
    detection: DetectionInfo | None


def normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", " ")


def direction_from_rect(x_offset: int, width: int, image_width: int) -> str:
    center_x = x_offset + width / 2
    if center_x < image_width / 3:
        return "左前方"
    if center_x > image_width * 2 / 3:
        return "右前方"
    return "正前方"


def detections_from_message(message: object, image_width: int, image_height: int) -> list[DetectionInfo]:
    detections: list[DetectionInfo] = []
    image_area = max(image_width * image_height, 1)
    for target in getattr(message, "targets", []):
        for roi in getattr(target, "rois", []):
            label = normalize_label(str(getattr(roi, "type", "")))
            if label not in DANGER_LABELS:
                continue
            rect = getattr(roi, "rect", None)
            if rect is None:
                continue
            x_offset = int(getattr(rect, "x_offset", 0))
            y_offset = int(getattr(rect, "y_offset", 0))
            width = int(getattr(rect, "width", 0))
            height = int(getattr(rect, "height", 0))
            if width <= 0 or height <= 0:
                continue
            detections.append(
                DetectionInfo(
                    label=label,
                    label_zh=DANGER_LABELS[label],
                    direction=direction_from_rect(x_offset, width, image_width),
                    confidence=float(getattr(roi, "confidence", 0.0)),
                    area_ratio=(width * height) / image_area,
                    x_offset=x_offset,
                    y_offset=y_offset,
                    width=width,
                    height=height,
                )
            )
    return detections


def choose_safety_event(
    detections: list[DetectionInfo],
    danger_area_ratio: float,
    caution_area_ratio: float,
) -> SafetyEvent | None:
    if not detections:
        return None

    ranked = sorted(
        detections,
        key=lambda item: (
            item.direction == "正前方",
            item.area_ratio,
            item.confidence,
        ),
        reverse=True,
    )
    best = ranked[0]
    if best.direction == "正前方" and best.area_ratio >= danger_area_ratio:
        return SafetyEvent(100, "前方危险，请停下", best)
    if best.direction == "正前方":
        return SafetyEvent(80, f"正前方有{best.label_zh}，请注意", best)
    if best.area_ratio >= caution_area_ratio:
        return SafetyEvent(60, f"{best.direction}有{best.label_zh}", best)
    return None


class CachedSpeaker:
    def __init__(
        self,
        audio_device: str,
        cache_dir: Path,
        tts_voice: str,
        volume: float,
        dry_run: bool = False,
    ) -> None:
        self.audio_device = audio_device
        self.cache_dir = cache_dir
        self.tts_voice = tts_voice
        self.volume = volume
        self.dry_run = dry_run
        self.queue: queue.PriorityQueue[tuple[int, int, str]] = queue.PriorityQueue()
        self.counter = 0
        self.current_process: subprocess.Popen[bytes] | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.stop_event.clear()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            if self.current_process and self.current_process.poll() is None:
                self.current_process.terminate()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=1.0)

    def say(self, priority: int, text: str) -> None:
        with self.lock:
            if self.current_process and self.current_process.poll() is None and priority >= 100:
                self.current_process.terminate()
            if priority >= 100:
                while True:
                    try:
                        self.queue.get_nowait()
                    except queue.Empty:
                        break
                    else:
                        self.queue.task_done()
            self.counter += 1
            self.queue.put((-priority, self.counter, text))

    def warmup(self, texts: list[str]) -> None:
        for text in texts:
            self._ensure_wav(text)

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                _, _, text = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._play(text)
            finally:
                self.queue.task_done()

    def _play(self, text: str) -> None:
        print(f"[播报] {text}", flush=True)
        if self.dry_run:
            return
        wav_path = self._ensure_wav(text)
        if wav_path is None:
            return
        command = ["aplay", "-D", self.audio_device, str(wav_path), "-q"]
        with self.lock:
            self.current_process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            process = self.current_process
        process.wait()

    def _ensure_wav(self, text: str) -> Path | None:
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in text)[:48]
        wav_path = self.cache_dir / f"{safe_name}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 1000:
            return wav_path

        mp3_path = self.cache_dir / f"{safe_name}.mp3"
        temp_wav_path = self.cache_dir / f"{safe_name}.raw.wav"
        try:
            edge_tts = [
                "edge-tts",
                "--text",
                text,
                "--voice",
                self.tts_voice,
                "--write-media",
                str(mp3_path),
            ]
            subprocess.run(edge_tts, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            ffmpeg = [
                "ffmpeg",
                "-i",
                str(mp3_path),
                "-filter:a",
                f"volume={self.volume}",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(wav_path),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
            ]
            subprocess.run(ffmpeg, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return wav_path
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[播报错误] 无法生成语音: {exc}", flush=True)
            return None
        finally:
            for path in (mp3_path, temp_wav_path):
                if path.exists():
                    try:
                        path.unlink()
                    except OSError:
                        pass


class AlertThrottler:
    def __init__(self, repeat_seconds: float, safe_clear_frames: int) -> None:
        self.repeat_seconds = repeat_seconds
        self.safe_clear_frames = safe_clear_frames
        self.last_text = ""
        self.last_time = 0.0
        self.clear_frames = 0

    def accept(self, event: SafetyEvent | None) -> SafetyEvent | None:
        now = time.monotonic()
        if event is None:
            self.clear_frames += 1
            if self.clear_frames >= self.safe_clear_frames:
                safe = SafetyEvent(30, "前方暂时安全", None)
                if self.last_text != safe.text and now - self.last_time >= self.repeat_seconds:
                    self.last_text = safe.text
                    self.last_time = now
                    return safe
            return None

        self.clear_frames = 0
        if event.priority >= 100:
            if event.text != self.last_text or now - self.last_time >= self.repeat_seconds:
                self.last_text = event.text
                self.last_time = now
                return event
            return None

        if event.text != self.last_text and now - self.last_time >= self.repeat_seconds:
            self.last_text = event.text
            self.last_time = now
            return event
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Subscribe BPU YOLO detections and speak safety alerts.")
    parser.add_argument("--topic", default="/hobot_dnn_detection", help="ROS detection topic")
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=640)
    parser.add_argument("--danger-area-ratio", type=float, default=0.18)
    parser.add_argument("--caution-area-ratio", type=float, default=0.08)
    parser.add_argument("--repeat-seconds", type=float, default=2.0)
    parser.add_argument("--safe-clear-frames", type=int, default=8)
    parser.add_argument("--audio-device", default=os.getenv("AUDIO_DEVICE", "plughw:1,0"))
    parser.add_argument("--cache-dir", default="/root/rdk_bpu_yolo/assets/audio_cache")
    parser.add_argument("--tts-voice", default=os.getenv("TTS_VOICE", "zh-CN-XiaoxiaoNeural"))
    parser.add_argument("--volume", type=float, default=float(os.getenv("TTS_VOLUME", "0.8")))
    parser.add_argument("--dry-run", action="store_true", help="print alerts without playing audio")
    parser.add_argument("--no-warmup", action="store_true", help="do not pre-generate common alert audio")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    try:
        import rclpy
        from ai_msgs.msg import PerceptionTargets
        from rclpy.node import Node
    except ImportError as exc:
        raise SystemExit("请先执行：source /opt/tros/humble/setup.bash") from exc

    speaker = CachedSpeaker(
        audio_device=args.audio_device,
        cache_dir=Path(args.cache_dir),
        tts_voice=args.tts_voice,
        volume=args.volume,
        dry_run=args.dry_run,
    )
    speaker.start()
    if not args.no_warmup and not args.dry_run:
        speaker.warmup(["前方危险，请停下", "前方暂时安全"])
    throttler = AlertThrottler(args.repeat_seconds, args.safe_clear_frames)

    class BpuSafetyNode(Node):
        def __init__(self) -> None:
            super().__init__("bpu_safety_speaker")
            self.create_subscription(PerceptionTargets, args.topic, self.on_detection, 10)
            self.get_logger().info(f"Listening to {args.topic}")

        def on_detection(self, message: object) -> None:
            detections = detections_from_message(message, args.image_width, args.image_height)
            event = choose_safety_event(detections, args.danger_area_ratio, args.caution_area_ratio)
            accepted = throttler.accept(event)
            if accepted is None:
                return
            detail = ""
            if accepted.detection is not None:
                d = accepted.detection
                detail = (
                    f" | {d.label}:{d.direction}:conf={d.confidence:.2f}:"
                    f"area={d.area_ratio:.3f}:rect={d.x_offset},{d.y_offset},{d.width},{d.height}"
                )
            print(f"[安全事件] {accepted.text}{detail}", flush=True)
            speaker.say(accepted.priority, accepted.text)

    rclpy.init()
    node = BpuSafetyNode()
    print("BPU 安全播报已启动。请确保官方 YOLO 正在发布 /hobot_dnn_detection。", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        speaker.stop_event.set()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
