from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import threading
import time


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3 realtime ASR test")
    parser.add_argument("--mic-device", default="plughw:0,0")
    parser.add_argument("--env-file", default="/root/rdk_bpu_yolo/.env")
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--silence-ms", type=int, default=400)
    parser.add_argument(
        "--url",
        default=(
            "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
            "?model=qwen3-asr-flash-realtime"
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    load_env(Path(args.env_file))
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise SystemExit("缺少DASHSCOPE_API_KEY")
    try:
        import websocket
    except ImportError as exc:
        raise SystemExit(
            "缺少websocket-client，请执行: pip3 install websocket-client"
        ) from exc

    ws = websocket.create_connection(
        args.url,
        header=[
            f"Authorization: Bearer {api_key}",
            "OpenAI-Beta: realtime=v1",
        ],
        timeout=10,
    )
    ws.settimeout(1.0)
    ws.send(
        json.dumps(
            {
                "event_id": f"session_{time.time_ns()}",
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "input_audio_format": "pcm",
                    "sample_rate": 16000,
                    "input_audio_transcription": {"language": "zh"},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.2,
                        "silence_duration_ms": args.silence_ms,
                    },
                },
            }
        )
    )

    finished = threading.Event()
    speech_started = threading.Event()
    final_text = {"value": ""}
    error_text = {"value": ""}

    def receive_events() -> None:
        while not finished.is_set():
            try:
                message = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception as exc:
                error_text["value"] = str(exc)
                finished.set()
                return
            if not message:
                continue
            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                continue
            event_type = event.get("type", "")
            if event_type == "input_audio_buffer.speech_started":
                speech_started.set()
                print("[实时ASR] 检测到说话", flush=True)
            elif event_type == "input_audio_buffer.speech_stopped":
                print("[实时ASR] 检测到句尾", flush=True)
            elif event_type == (
                "conversation.item.input_audio_transcription.text"
            ):
                partial = str(event.get("text", "")) + str(
                    event.get("stash", "")
                )
                print(f"\r[实时文本] {partial}   ", end="", flush=True)
            elif event_type == (
                "conversation.item.input_audio_transcription.completed"
            ):
                final_text["value"] = str(event.get("transcript", "")).strip()
                print(f"\n[最终结果] {final_text['value']}", flush=True)
                finished.set()
            elif event_type in ("error", "session.error"):
                error_text["value"] = json.dumps(event, ensure_ascii=False)
                finished.set()

    receiver = threading.Thread(target=receive_events, daemon=True)
    receiver.start()
    recorder = subprocess.Popen(
        [
            "arecord",
            "-q",
            "-D",
            args.mic_device,
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-r",
            "16000",
            "-c",
            "1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    print("请开始说话，停顿约0.4秒后自动完成识别……", flush=True)
    started = time.monotonic()
    chunk_bytes = 3200  # PCM16/16kHz mono: 100 ms
    try:
        if recorder.stdout is None:
            raise RuntimeError("无法读取麦克风")
        while (
            not finished.is_set()
            and time.monotonic() - started < args.max_seconds
        ):
            chunk = recorder.stdout.read(chunk_bytes)
            if len(chunk) != chunk_bytes:
                break
            ws.send(
                json.dumps(
                    {
                        "event_id": f"audio_{time.time_ns()}",
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode("ascii"),
                    }
                )
            )
        if not finished.is_set():
            print("\n[实时ASR] 等待超时", flush=True)
    finally:
        if recorder.poll() is None:
            recorder.terminate()
        try:
            recorder.wait(timeout=1)
        except subprocess.TimeoutExpired:
            recorder.kill()
            recorder.wait()
        try:
            ws.send(
                json.dumps(
                    {
                        "event_id": f"finish_{time.time_ns()}",
                        "type": "session.finish",
                    }
                )
            )
        except Exception:
            pass
        ws.close()
    if error_text["value"]:
        raise SystemExit(f"实时ASR失败: {error_text['value']}")
    if not final_text["value"]:
        raise SystemExit("实时ASR没有返回最终文本")


if __name__ == "__main__":
    main()
