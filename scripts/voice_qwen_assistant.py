from __future__ import annotations

import argparse
from array import array
import base64
from dataclasses import dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time
import wave
from collections import deque

from bpu_safety_speaker import CachedSpeaker


SCRIPT_VERSION = "2.2.2-realtime-ready-gate"


WAKE_WORDS = (
    "小导小导",
    "小岛小岛",
    "小道小道",
    "小导",
    "小岛",
    "小道",
    "导盲助手",
)


class RecordingStatus(str, Enum):
    NO_SPEECH = "NO_SPEECH"
    RECORDED = "RECORDED"


class AsrStatus(str, Enum):
    SUCCESS = "SUCCESS"
    EMPTY_RESULT = "EMPTY_RESULT"
    API_ERROR = "API_ERROR"


@dataclass(frozen=True)
class RecordingResult:
    status: RecordingStatus
    path: Path
    diagnostics: dict[str, int | float | str] = field(default_factory=dict)


@dataclass(frozen=True)
class AsrResult:
    status: AsrStatus
    text: str = ""
    http_status: int | None = None
    service_status: int | str | None = None
    message: str = ""
    request_id: str = ""
    diagnostics: dict[str, int | float | str] = field(default_factory=dict)


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def record_wav(device: str, path: Path, seconds: int) -> None:
    command = [
        "arecord",
        "-q",
        "-D",
        device,
        "-d",
        str(seconds),
        "-f",
        "S16_LE",
        "-r",
        "16000",
        "-c",
        "1",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not path.exists() or path.stat().st_size < 1000:
        error = result.stderr.strip() or "recorded file is empty"
        raise RuntimeError(f"录音失败: {error}")


def frame_rms(pcm_data: bytes) -> float:
    samples = array("h")
    samples.frombytes(pcm_data)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 0.0
    # Remove a possible microphone DC offset.  A DC offset otherwise looks like
    # permanent "sound" and makes automatic VAD calibration unreliable.
    mean = sum(samples) / len(samples)
    return math.sqrt(
        sum((sample - mean) * (sample - mean) for sample in samples) / len(samples)
    )


def percentile(values: list[float], ratio: float) -> float:
    """Small dependency-free percentile helper."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * ratio)))
    return ordered[index]


def record_speech_wav(
    device: str,
    path: Path,
    max_seconds: float,
    start_timeout: float,
    silence_seconds: float,
    rms_threshold: float,
    debug: bool = False,
) -> RecordingResult:
    """Record one utterance, starting and stopping according to signal energy."""
    sample_rate = 16000
    frame_ms = 30
    frame_bytes = sample_rate * 2 * frame_ms // 1000
    warmup_frames = max(1, int(0.24 * 1000 / frame_ms))
    pre_roll_frames = max(1, int(0.3 * 1000 / frame_ms))
    tail_frames = max(1, int(0.2 * 1000 / frame_ms))
    calibration_frames = max(1, int(0.45 * 1000 / frame_ms))
    silence_frames = max(1, int(silence_seconds * 1000 / frame_ms))
    max_frames = max(1, int(max_seconds * 1000 / frame_ms))
    start_frames = max(1, int(start_timeout * 1000 / frame_ms))
    trigger_frames = 3
    strong_trigger_rms = 500.0
    command = [
        "arecord",
        "-q",
        "-D",
        device,
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-r",
        str(sample_rate),
        "-c",
        "1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
    recorded: list[bytes] = []
    speaking = False
    quiet_count = 0
    loud_count = 0
    peak_rms = 0.0
    noise_samples: list[float] = []
    calibration_audio: list[bytes] = []
    fallback_audio: list[bytes] = []
    fallback_used = False
    effective_threshold = rms_threshold
    release_threshold = rms_threshold
    noise_floor = 0.0
    capture_finished_normally = False
    stopped_by_us = False
    input_frames = 0
    short_reads = 0
    last_read_bytes = frame_bytes
    try:
        if process.stdout is None:
            raise RuntimeError("无法读取麦克风音频流")
        for frame_index in range(warmup_frames + start_frames + max_frames):
            frame = process.stdout.read(frame_bytes)
            if len(frame) != frame_bytes:
                short_reads += 1
                last_read_bytes = len(frame)
                break
            input_frames += 1
            # USB/ALSA capture devices can emit a full-scale click in the
            # first buffers after opening. Never use those buffers for noise
            # calibration or speech triggering.
            if input_frames <= warmup_frames:
                continue
            fallback_audio.append(frame)
            rms = frame_rms(frame)
            peak_rms = max(peak_rms, rms)
            if rms_threshold <= 0 and len(noise_samples) < calibration_frames:
                noise_samples.append(rms)
                calibration_audio.append(frame)
                pre_roll.append(frame)
                if len(noise_samples) == calibration_frames:
                    # The user often starts speaking immediately.  Using the
                    # median of the whole calibration window then mistakes
                    # speech for noise and makes the threshold unreachable.
                    # A low percentile represents the quiet parts much better.
                    noise_floor = percentile(noise_samples, 0.2)
                    spread = statistics.median(
                        abs(value - noise_floor) for value in noise_samples
                    )
                    effective_threshold = min(
                        900.0,
                        max(35.0, noise_floor * 1.75 + max(20.0, spread * 2.5)),
                    )
                    release_threshold = max(
                        25.0, noise_floor * 1.35 + max(10.0, spread)
                    )
                    if debug:
                        print(
                            f"[VAD调试] noise_rms={round(noise_floor)}, "
                            f"start_threshold={round(effective_threshold)}, "
                            f"release_threshold={round(release_threshold)}",
                            flush=True,
                        )
                    # The user may start speaking while the initial noise
                    # calibration is still running. Re-evaluate the most
                    # recent calibration frames immediately; otherwise a
                    # short wake phrase can finish before normal VAD begins.
                    trigger_index: int | None = None
                    for index in range(
                        0, len(noise_samples) - trigger_frames + 1
                    ):
                        window = noise_samples[index : index + trigger_frames]
                        if all(
                            value >= effective_threshold for value in window
                        ):
                            trigger_index = index
                            break
                    if trigger_index is None:
                        for index, value in enumerate(noise_samples):
                            if value >= max(
                                strong_trigger_rms,
                                effective_threshold * 8,
                            ):
                                trigger_index = index
                                break
                    if trigger_index is not None:
                        speaking = True
                        capture_start = max(0, trigger_index - pre_roll_frames)
                        recorded.extend(calibration_audio[capture_start:])
                        loud_count = trigger_frames
                        quiet_count = 0
                        if debug:
                            print(
                                "[VAD调试] 校准期间检测到人声，"
                                f"trigger_frame={trigger_index}, "
                                f"captured_frames={len(recorded)}",
                                flush=True,
                            )
                continue
            if not speaking:
                pre_roll.append(frame)
                strong_trigger = rms >= max(
                    strong_trigger_rms,
                    effective_threshold * 8,
                )
                if strong_trigger:
                    speaking = True
                    recorded.extend(pre_roll)
                    quiet_count = 0
                elif rms >= effective_threshold:
                    loud_count += 1
                    if loud_count >= trigger_frames:
                        speaking = True
                        recorded.extend(pre_roll)
                        quiet_count = 0
                else:
                    loud_count = 0
                    # Slowly follow a changing room noise level while waiting,
                    # but never let a sudden voice raise the threshold.
                    if rms_threshold <= 0 and rms < effective_threshold * 0.8:
                        noise_floor = noise_floor * 0.98 + rms * 0.02
                        effective_threshold = min(
                            900.0, max(35.0, noise_floor * 1.75 + 20.0)
                        )
                        release_threshold = max(25.0, noise_floor * 1.35 + 10.0)
                listening_frames = input_frames - warmup_frames
                if not speaking and listening_frames >= start_frames:
                    # Some USB microphones expose speech as sparse high-energy
                    # bursts that never satisfy the consecutive-frame VAD.
                    # Preserve the complete listening window and let ASR make
                    # the final speech/no-speech decision.
                    if peak_rms >= max(
                        strong_trigger_rms,
                        effective_threshold * 8,
                    ):
                        speaking = True
                        recorded = fallback_audio.copy()
                        fallback_used = True
                    capture_finished_normally = True
                    break
                continue
            recorded.append(frame)
            quiet_count = quiet_count + 1 if rms < release_threshold else 0
            if quiet_count >= silence_frames or len(recorded) >= max_frames:
                # Keep a short quiet tail. Removing the entire quiet run can
                # clip low-energy Chinese finals immediately before silence.
                trim_frames = max(0, quiet_count - tail_frames)
                if trim_frames:
                    del recorded[-trim_frames:]
                capture_finished_normally = True
                break
        else:
            capture_finished_normally = True
    finally:
        if process.poll() is None:
            stopped_by_us = True
            process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    stderr_text = (
        process.stderr.read().decode("utf-8", errors="replace").strip()
        if process.stderr is not None
        else ""
    )
    # arecord often exits with code 1 and prints
    # "pcm_read: Interrupted system call" when our VAD deliberately sends
    # SIGTERM after silence or a timeout.  That is a normal capture stop, not a
    # microphone/ASR failure.  Only report it when the stream ended by itself.
    if process.returncode != 0 and not (
        capture_finished_normally and stopped_by_us
    ):
        raise RuntimeError(
            f"麦克风录音进程失败(device={device}): "
            f"{stderr_text or f'arecord退出码 {process.returncode}'}"
        )
    if not noise_samples and not recorded:
        raise RuntimeError(
            f"麦克风没有返回音频数据(device={device})；"
            "请执行 arecord -l 查看声卡，并设置正确的 --mic-device"
        )

    if debug:
        print(
            f"[VAD调试] detected={speaking}, peak_rms={round(peak_rms)}, "
            f"noise_rms={round(noise_floor)}, "
            f"start_threshold={round(effective_threshold)}, "
            f"release_threshold={round(release_threshold)}, "
            f"input_frames={input_frames}, "
            f"recorded_frames={len(recorded)}, "
            f"short_reads={short_reads}, "
            f"last_read_bytes={last_read_bytes}",
            flush=True,
        )
    base_diagnostics: dict[str, int | float | str] = {
        "threshold": round(effective_threshold),
        "release_threshold": round(release_threshold),
        "noise_rms": round(noise_floor),
        "peak_rms": round(peak_rms),
        "input_frames": input_frames,
        "recorded_frames": len(recorded),
        "short_reads": short_reads,
        "last_read_bytes": last_read_bytes,
        "warmup_frames": warmup_frames,
        "pre_roll_frames": pre_roll_frames,
        "tail_frames": tail_frames,
        "strong_trigger_rms": round(
            max(strong_trigger_rms, effective_threshold * 8)
        ),
        "fallback_used": str(fallback_used).lower(),
    }
    if not speaking or not recorded:
        return RecordingResult(RecordingStatus.NO_SPEECH, path, base_diagnostics)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"".join(recorded))
    pcm_data = b"".join(recorded)
    diagnostics = {
        **base_diagnostics,
        **pcm_diagnostics(pcm_data),
        "wav_bytes": path.stat().st_size,
        "duration_seconds": round(len(pcm_data) / (sample_rate * 2), 2),
    }
    return RecordingResult(RecordingStatus.RECORDED, path, diagnostics)


def create_aliyun_token() -> str:
    try:
        from aliyunsdkcore.client import AcsClient
        from aliyunsdkcore.request import CommonRequest
    except ImportError as exc:
        raise RuntimeError("缺少 aliyun-python-sdk-core") from exc

    access_key_id = os.getenv("ALIYUN_ACCESS_KEY_ID", "")
    access_key_secret = os.getenv("ALIYUN_ACCESS_KEY_SECRET", "")
    if not access_key_id or not access_key_secret:
        raise RuntimeError("缺少 ALIYUN_ACCESS_KEY_ID/ALIYUN_ACCESS_KEY_SECRET")
    client = AcsClient(access_key_id, access_key_secret, "cn-shanghai")
    request = CommonRequest()
    request.set_accept_format("json")
    request.set_domain("nls-meta.cn-shanghai.aliyuncs.com")
    request.set_method("POST")
    request.set_protocol_type("https")
    request.set_version("2019-02-28")
    request.set_action_name("CreateToken")
    response = client.do_action_with_exception(request)
    return json.loads(response)["Token"]["Id"]


def pcm_diagnostics(pcm_data: bytes) -> dict[str, int | float | str]:
    samples = array("h")
    samples.frombytes(pcm_data)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return {"pcm_bytes": 0, "rms": 0, "peak": 0, "dbfs": "-inf"}
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    peak = max(abs(sample) for sample in samples)
    dbfs = 20 * math.log10(rms / 32768) if rms else float("-inf")
    return {
        "pcm_bytes": len(pcm_data),
        "rms": round(rms),
        "peak": peak,
        "dbfs": round(dbfs, 1) if math.isfinite(dbfs) else "-inf",
    }


def online_asr(wav_path: Path, debug: bool = False) -> AsrResult:
    diagnostics: dict[str, int | float | str] = {
        "asr_stage": "qwen3-asr-flash"
    }
    try:
        import requests

        api_key = os.getenv("DASHSCOPE_API_KEY", "")
        if not api_key:
            raise RuntimeError("缺少 DASHSCOPE_API_KEY")
        with wave.open(str(wav_path), "rb") as wav_file:
            if (
                wav_file.getnchannels() != 1
                or wav_file.getsampwidth() != 2
                or wav_file.getframerate() != 16000
            ):
                raise RuntimeError("ASR音频必须是16kHz、16位、单声道WAV")
            frame_count = wav_file.getnframes()
            pcm_data = wav_file.readframes(frame_count)
        wav_data = wav_path.read_bytes()
        diagnostics = {
            **diagnostics,
            **pcm_diagnostics(pcm_data),
            "wav_bytes": wav_path.stat().st_size,
            "duration_seconds": round(frame_count / 16000, 2),
        }
        endpoint = os.getenv(
            "QWEN_ASR_ENDPOINT",
            "https://dashscope.aliyuncs.com/"
            "compatible-mode/v1/chat/completions",
        )
        model = os.getenv("QWEN_ASR_MODEL", "qwen3-asr-flash")
        audio_data_url = (
            "data:audio/wav;base64,"
            + base64.b64encode(wav_data).decode("ascii")
        )
        request_started = time.monotonic()
        response = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": audio_data_url},
                            }
                        ],
                    }
                ],
                "stream": False,
                "asr_options": {
                    "language": "zh",
                    "enable_itn": True,
                },
            },
            timeout=(10, 60),
        )
        latency_ms = round((time.monotonic() - request_started) * 1000)
        diagnostics["asr_latency_ms"] = latency_ms
        raw_body = response.text
        if response.status_code != 200:
            preview = raw_body[:500].replace("\n", " ")
            raise RuntimeError(
                "Qwen3 ASR HTTP请求失败；"
                f"http_status={response.status_code}, "
                f"latency_ms={latency_ms}, body={preview or '<empty>'}"
            )
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            content_type = response.headers.get("Content-Type", "")
            preview = raw_body[:500].replace("\n", " ")
            raise RuntimeError(
                "Qwen3 ASR响应不是有效JSON；"
                f"http_status={response.status_code}, "
                f"content_type={content_type or '-'}, body={preview or '<empty>'}"
            ) from exc
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Qwen3 ASR响应JSON类型异常: {type(payload).__name__}"
            )
        request_id = str(payload.get("id", ""))
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(
                "Qwen3 ASR响应缺少choices；"
                f"body={raw_body[:500].replace(chr(10), ' ')}"
            )
        first_choice = choices[0]
        message_data = (
            first_choice.get("message")
            if isinstance(first_choice, dict)
            else None
        )
        if not isinstance(message_data, dict):
            raise RuntimeError("Qwen3 ASR响应缺少message")
        raw_result = message_data.get("content")
        text = "" if raw_result is None else str(raw_result).strip()
        service_status: int | str = "completed"
        message = ""
        if debug:
            diagnostic = {
                **diagnostics,
                "endpoint": endpoint,
                "model": model,
                "http_status": response.status_code,
                "status": service_status,
                "request_id": request_id,
                "result": text,
                "response_body": raw_body[:1000],
            }
            print(f"[ASR调试] {json.dumps(diagnostic, ensure_ascii=False)}", flush=True)
        if not text:
            duration = float(diagnostics.get("duration_seconds", 0))
            rms = float(diagnostics.get("rms", 0))
            if duration < 0.25:
                diagnostics["empty_reason"] = "audio_too_short"
            elif rms < 35:
                diagnostics["empty_reason"] = "audio_level_too_low"
            else:
                diagnostics["empty_reason"] = "qwen3_returned_empty_text"
        return AsrResult(
            AsrStatus.SUCCESS if text else AsrStatus.EMPTY_RESULT,
            text=text,
            http_status=response.status_code,
            service_status=service_status,
            message=message,
            request_id=request_id,
            diagnostics=diagnostics,
        )
    except Exception as exc:
        result = AsrResult(
            AsrStatus.API_ERROR,
            message=str(exc),
            diagnostics=diagnostics,
        )
        if debug:
            print(
                f"[ASR调试] {json.dumps({'error': str(exc), **diagnostics}, ensure_ascii=False)}",
                flush=True,
            )
        return result


def read_guide_state(path: Path) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("视觉状态不是JSON对象")
        age_seconds = max(0.0, time.time() - path.stat().st_mtime)
        state["_vision_available"] = age_seconds <= 3.0
        state["_state_age_seconds"] = round(age_seconds, 2)
        return state
    except (OSError, ValueError, json.JSONDecodeError):
        return {
            "safe": False,
            "message": "视觉状态未连接，无法判断前方是否安全",
            "objects": [],
            "occupancy": {"left": 0.0, "center": 0.0, "right": 0.0},
            "_vision_available": False,
        }


def answer_vision_question(question: str, state: dict) -> str | None:
    if not state.get("_vision_available", True):
        return "视觉状态未连接，我现在无法判断前方是否安全"
    if any(word in question for word in ("前方有什么", "前面有什么", "看到什么")):
        objects = state.get("objects", [])
        if not objects:
            return "目前没有识别到明显障碍"
        descriptions: list[str] = []
        for item in objects:
            description = f"{item.get('direction', '')}有{item.get('label_zh', '障碍')}"
            if description not in descriptions:
                descriptions.append(description)
            if len(descriptions) >= 3:
                break
        return "，".join(descriptions)
    if any(word in question for word in ("安全吗", "是否安全", "前方情况")):
        return str(state.get("message", "暂时没有获取到视觉状态"))
    if any(word in question for word in ("哪边能走", "哪边可以走", "往哪走", "怎么绕")):
        occupancy = state.get("occupancy", {})
        left = float(occupancy.get("left", 0.0))
        right = float(occupancy.get("right", 0.0))
        if left >= 0.35 and right >= 0.35:
            return "左右两侧都有障碍，请原地等待"
        if left < right:
            return "左侧相对空闲，请确认后向左移动"
        return "右侧相对空闲，请确认后向右移动"
    return None


def qwen_answer(question: str, state: dict) -> str:
    try:
        import dashscope
        from dashscope import Generation
    except ImportError as exc:
        raise RuntimeError("缺少 dashscope，请执行 pip install dashscope") from exc

    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY")
    dashscope.api_key = api_key
    context = json.dumps(compress_state(state), ensure_ascii=False)
    started_at = time.monotonic()
    response = Generation.call(
        model=os.getenv("QWEN_MODEL", "qwen3.6-flash"),
        messages=[
            {
                "role": "system",
                "content": (
                    "你是中文导盲助手。回答必须简短、明确，最多三句话。"
                    "不要编造距离、位置或地图路线。视觉安全提醒优先。"
                ),
            },
            {
                "role": "user",
                "content": f"当前视觉状态：{context}\n用户问题：{question}",
            },
        ],
        result_format="message",
        enable_thinking=False,
        max_tokens=96,
        temperature=0.2,
    )
    latency_ms = round((time.monotonic() - started_at) * 1000)
    print(f"[性能] Qwen回答耗时={latency_ms}ms", flush=True)
    if response.status_code != 200:
        raise RuntimeError(f"千问调用失败: {response.code} {response.message}")
    return str(response.output.choices[0].message.content).strip()


class AssistantSpeaker:
    def __init__(self, device: str, cache_dir: Path, state_path: Path) -> None:
        self.device = device
        self.state_path = state_path
        self.listening = threading.Event()
        self.capture_contaminated = threading.Event()
        self._emergency = threading.Event()
        self._playback_lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._current_process: subprocess.Popen | None = None
        self._profile_cache = cache_dir / "playback_profiles"
        self._profile_cache.mkdir(parents=True, exist_ok=True)
        self.cache = CachedSpeaker(
            audio_device=device,
            cache_dir=cache_dir,
            tts_voice="zh-CN-XiaoxiaoNeural",
            volume=0.8,
        )

    def _ensure_wav_with_retry(self, text: str) -> Path | None:
        """Retry transient edge-tts/network failures once."""
        for attempt in range(2):
            wav_path = self.cache._ensure_wav(text)
            if wav_path is not None:
                path = Path(wav_path)
                if path.exists() and path.stat().st_size > 1000:
                    return path
            if attempt == 0:
                print("[TTS重试] 首次生成失败，正在重试", flush=True)
                time.sleep(0.35)
        print("[TTS失败] 连续两次无法生成语音", flush=True)
        return None

    def _playback_wav(self, wav_path: Path, priority: bool) -> Path:
        profile = "danger_fast_loud" if priority else "normal_quiet"
        output_path = self._profile_cache / f"{wav_path.stem}_{profile}.wav"
        if output_path.exists() and output_path.stat().st_size > 1000:
            return output_path
        audio_filter = (
            "atempo=1.35,volume=1.15"
            if priority
            else "volume=0.38"
        )
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-filter:a",
                audio_filter,
                str(output_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if (
            result.returncode == 0
            and output_path.exists()
            and output_path.stat().st_size > 1000
        ):
            return output_path
        return wav_path

    def speak(
        self,
        text: str,
        priority: bool = False,
        interrupt_on_danger: bool = True,
    ) -> None:
        if not text:
            return
        if self.listening.is_set():
            self.capture_contaminated.set()
        if priority:
            self._emergency.set()
            with self._process_lock:
                if (
                    self._current_process is not None
                    and self._current_process.poll() is None
                ):
                    self._current_process.terminate()
        with self._playback_lock:
            if not priority and self._emergency.is_set():
                return
            label = "紧急播报" if priority else "AI回复"
            print(f"[{label}] {text}", flush=True)
            prepare_started = time.monotonic()
            wav_path = self._ensure_wav_with_retry(text)
            if wav_path is None:
                if priority:
                    self._emergency.clear()
                return
            synthesis_ms = round(
                (time.monotonic() - prepare_started) * 1000
            )
            profile_started = time.monotonic()
            wav_path = self._playback_wav(wav_path, priority)
            profile_ms = round(
                (time.monotonic() - profile_started) * 1000
            )
            print(
                f"[性能] TTS准备={synthesis_ms}ms, "
                f"音频处理={profile_ms}ms",
                flush=True,
            )
            process = subprocess.Popen(
                ["aplay", "-q", "-D", self.device, str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with self._process_lock:
                self._current_process = process
            try:
                while process.poll() is None:
                    if not priority:
                        state = read_guide_state(self.state_path)
                        if (
                            (
                                interrupt_on_danger
                                and state.get("_vision_available", True)
                                and not state.get("safe", True)
                            )
                            or self._emergency.is_set()
                        ):
                            process.terminate()
                            break
                    time.sleep(0.05 if priority else 0.1)
            finally:
                with self._process_lock:
                    if self._current_process is process:
                        self._current_process = None
                if priority:
                    self._emergency.clear()


def compress_state(state: dict) -> dict:
    """Keep only bounded, safety-relevant vision context for Qwen."""
    raw_objects = state.get("objects", [])
    objects = raw_objects[-5:] if isinstance(raw_objects, list) else []
    compact_objects: list[dict] = []
    for item in objects:
        if not isinstance(item, dict):
            continue
        compact_item: dict[str, object] = {}
        if "label_zh" in item:
            compact_item["label_zh"] = str(item["label_zh"])[:10]
        if "direction" in item:
            compact_item["direction"] = str(item["direction"])[:8]
        for key in ("distance", "confidence"):
            value = item.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                compact_item[key] = round(float(value), 3)
        compact_objects.append(compact_item)
    occupancy = state.get("occupancy", {})
    if not isinstance(occupancy, dict):
        occupancy = {}
    return {
        "safe": bool(state.get("safe", True)),
        "message": str(state.get("message", ""))[:200],
        "objects": compact_objects,
        "occupancy": {
            key: round(float(value), 3)
            if isinstance((value := occupancy.get(key, 0.0)), (int, float))
            and math.isfinite(float(value))
            else 0.0
            for key in ("left", "center", "right")
        },
    }


def vision_signature(state: dict) -> tuple:
    if not state.get("_vision_available", True):
        return ("vision_unavailable",)
    compact = compress_state(state)
    objects = tuple(
        (
            item.get("direction", ""),
            item.get("label_zh", ""),
        )
        for item in compact["objects"][:3]
    )
    occupancy = compact["occupancy"]
    occupancy_buckets = tuple(
        round(float(occupancy.get(key, 0.0)), 1)
        for key in ("left", "center", "right")
    )
    if not compact["safe"]:
        # Do not treat per-frame occupancy jitter as a new emergency. The
        # object type and direction are the stable safety identity.
        return (False, objects)
    return (True, compact["message"], objects, occupancy_buckets)


def spoken_object_label(label: object) -> str:
    """Return an unambiguous label for Chinese TTS pronunciation."""
    text = str(label or "障碍").strip()
    return {
        "行人": "人",
        "person": "人",
    }.get(text, text)


def vision_broadcast_text(state: dict) -> tuple[str, bool]:
    if not state.get("_vision_available", True):
        return "视觉状态未连接，无法判断周围是否安全", False
    compact = compress_state(state)
    safe = bool(compact["safe"])
    message = str(compact["message"]).strip()
    if not safe:
        objects = compact["objects"]
        if objects:
            primary = objects[0]
            direction = str(primary.get("direction", "前方"))
            label = spoken_object_label(primary.get("label_zh", "障碍"))
            return f"危险，{direction}有{label}，请立即停下", True
        return (message or "注意危险，请立即停下"), True

    objects = compact["objects"][:3]
    descriptions: list[str] = []
    for item in objects:
        label = spoken_object_label(item.get("label_zh", "障碍"))
        direction = str(item.get("direction", "前方"))
        description = f"{direction}有{label}"
        if description not in descriptions:
            descriptions.append(description)

    occupancy = compact["occupancy"]
    left = float(occupancy.get("left", 0.0))
    center = float(occupancy.get("center", 0.0))
    right = float(occupancy.get("right", 0.0))
    front_objects = [
        item
        for item in objects
        if any(
            word in str(item.get("direction", ""))
            for word in ("前", "中", "正")
        )
    ]
    if front_objects or center >= 0.6:
        if front_objects:
            labels = "和".join(
                dict.fromkeys(
                    spoken_object_label(item.get("label_zh", "障碍"))
                    for item in front_objects[:2]
                )
            )
            descriptions = [f"前方有{labels}"] + [
                item for item in descriptions if not item.startswith("前方")
            ]
        else:
            descriptions.insert(0, "前方通道受阻")
        if left >= 0.35 and right >= 0.35:
            descriptions.append("左右均受阻，请立即停下")
        elif left + 0.1 < right:
            descriptions.append("左侧通道相对空闲，请向左避让")
        elif right + 0.1 < left:
            descriptions.append("右侧通道相对空闲，请向右避让")
        else:
            descriptions.append("请减速并确认安全方向")
    elif objects:
        primary_direction = str(objects[0].get("direction", ""))
        if "左" in primary_direction and right < 0.35:
            descriptions.append("请向右侧避让")
        elif "右" in primary_direction and left < 0.35:
            descriptions.append("请向左侧避让")
    return "，".join(descriptions[:4]), False


def vision_broadcast_loop(
    state_path: Path,
    speaker: AssistantSpeaker,
    poll_seconds: float,
    normal_cooldown: float,
) -> None:
    initial_state = read_guide_state(state_path)
    last_signature: tuple | None = vision_signature(initial_state)
    last_available = bool(initial_state.get("_vision_available", True))
    last_normal_time = 0.0
    last_danger_time = (
        time.monotonic() if not initial_state.get("safe", True) else 0.0
    )
    while True:
        try:
            state = read_guide_state(state_path)
            signature = vision_signature(state)
            now = time.monotonic()
            text, danger = vision_broadcast_text(state)
            changed = signature != last_signature
            available = bool(state.get("_vision_available", True))
            if available and not last_available:
                connected_text = (
                    f"视觉已连接，{text}"
                    if text
                    else "视觉已连接，正在实时检测周围环境"
                )
                print(f"[视觉连接] {connected_text}", flush=True)
                speaker.speak(
                    connected_text,
                    priority=danger,
                    interrupt_on_danger=False,
                )
                last_normal_time = time.monotonic()
                last_signature = signature
            elif not available and last_available:
                disconnected_text = "视觉连接中断，语音功能仍然可用"
                print(f"[视觉断开] {disconnected_text}", flush=True)
                speaker.speak(disconnected_text, interrupt_on_danger=False)
                last_normal_time = time.monotonic()
                last_signature = signature
            elif danger:
                if text and (changed or now - last_danger_time >= 5.0):
                    print(f"[视觉事件] {text}", flush=True)
                    speaker.speak(text, priority=True)
                    last_danger_time = time.monotonic()
                last_signature = signature
            elif (
                text
                and changed
                and not speaker.listening.is_set()
                and now - last_normal_time >= normal_cooldown
            ):
                print(f"[环境播报] {text}", flush=True)
                speaker.speak(text)
                last_normal_time = time.monotonic()
                last_signature = signature
            elif not text:
                last_signature = signature
            last_available = available
        except Exception as exc:
            print(f"[视觉播报错误] {exc}", flush=True)
        time.sleep(max(0.2, poll_seconds))


def remove_wake_word(text: str) -> tuple[bool, str]:
    found = False
    cleaned = text
    for wake_word in WAKE_WORDS:
        if wake_word in cleaned:
            found = True
            cleaned = cleaned.replace(wake_word, "")
    return found, cleaned.strip(" ，,。？！?!")


def handle_question(question: str, state_path: Path) -> str:
    state = read_guide_state(state_path)
    local_answer = answer_vision_question(question, state)
    if local_answer:
        return local_answer
    if any(word in question for word in ("导航", "带我去", "怎么去", "地图")):
        return "地图服务还没有配置，请先设置起点和高德地图密钥"
    return qwen_answer(question, state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wake, online ASR, Qwen and TTS assistant.")
    parser.add_argument("--mic-device", default="plughw:0,0")
    parser.add_argument("--speaker-device", default="plughw:0,0")
    parser.add_argument("--record-seconds", type=int, default=3)
    recording_mode = parser.add_mutually_exclusive_group()
    recording_mode.add_argument(
        "--fixed-recording",
        dest="fixed_recording",
        action="store_true",
        help="使用固定时长录音（默认）",
    )
    recording_mode.add_argument(
        "--vad-recording",
        dest="fixed_recording",
        action="store_false",
        help="启用实验性的VAD语音起止检测",
    )
    parser.set_defaults(fixed_recording=True)
    parser.add_argument("--start-timeout", type=float, default=6.0)
    parser.add_argument("--silence-seconds", type=float, default=0.8)
    parser.add_argument(
        "--vad-rms",
        type=float,
        default=0.0,
        help="VAD音量阈值；0表示根据环境底噪自动计算",
    )
    parser.add_argument("--record-path", default="/tmp/guide_question.wav")
    parser.add_argument("--state-json", default="/tmp/guide_dog_state.json")
    parser.add_argument("--env-file", default="/root/rdk_bpu_yolo/.env")
    parser.add_argument("--text", help="Skip recording/ASR and test one text question")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--debug-asr", action="store_true")
    parser.add_argument(
        "--no-vision-broadcast",
        action="store_true",
        help="关闭YOLO视觉状态的自动环境播报",
    )
    parser.add_argument("--vision-poll-seconds", type=float, default=0.1)
    parser.add_argument("--vision-cooldown", type=float, default=3.0)
    parser.add_argument(
        "--conversation-timeout",
        type=float,
        default=20.0,
        help="唤醒后无需重复唤醒的连续对话秒数",
    )
    parser.add_argument(
        "--fast-dialog",
        action="store_true",
        help="允许“小导小导+问题”单句执行，降低首次响应延迟",
    )
    parser.add_argument(
        "--streaming-asr",
        action="store_true",
        help="使用Qwen3 WebSocket实时ASR和服务端VAD",
    )
    parser.add_argument("--streaming-max-seconds", type=float, default=10.0)
    parser.add_argument("--streaming-silence-ms", type=int, default=400)
    parser.add_argument(
        "--streaming-vad-threshold",
        type=float,
        default=0.3,
        help="服务端VAD阈值，越高越不容易被环境噪声触发",
    )
    return parser


def capture_question(args: argparse.Namespace, record_path: Path) -> RecordingResult:
    if args.fixed_recording:
        record_wav(args.mic_device, record_path, args.record_seconds)
        with wave.open(str(record_path), "rb") as wav_file:
            pcm_data = wav_file.readframes(wav_file.getnframes())
            duration = wav_file.getnframes() / wav_file.getframerate()
        return RecordingResult(
            RecordingStatus.RECORDED,
            record_path,
            {
                **pcm_diagnostics(pcm_data),
                "wav_bytes": record_path.stat().st_size,
                "duration_seconds": round(duration, 2),
                "threshold": "fixed-recording",
            },
        )
    return record_speech_wav(
        args.mic_device,
        record_path,
        max_seconds=args.record_seconds,
        start_timeout=args.start_timeout,
        silence_seconds=args.silence_seconds,
        rms_threshold=args.vad_rms,
        debug=args.debug_asr,
    )


def capture_while_listening(
    args: argparse.Namespace,
    record_path: Path,
    speaker: AssistantSpeaker,
) -> RecordingResult:
    speaker.capture_contaminated.clear()
    speaker.listening.set()
    try:
        result = capture_question(args, record_path)
    finally:
        speaker.listening.clear()
    if speaker.capture_contaminated.is_set():
        return RecordingResult(
            RecordingStatus.NO_SPEECH,
            record_path,
            {
                **result.diagnostics,
                "discard_reason": "tts_played_during_recording",
            },
        )
    return result


def realtime_asr_once(
    args: argparse.Namespace,
    speaker: AssistantSpeaker,
) -> AsrResult:
    try:
        import websocket
    except ImportError:
        return AsrResult(
            AsrStatus.API_ERROR,
            message="缺少websocket-client",
        )
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        return AsrResult(
            AsrStatus.API_ERROR,
            message="缺少DASHSCOPE_API_KEY",
        )
    url = (
        "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
        "?model=qwen3-asr-flash-realtime"
    )
    started_at = time.monotonic()
    final_text = {"value": ""}
    error_text = {"value": ""}
    finished = threading.Event()
    session_ready = threading.Event()
    ws = None
    recorder = None
    speaker.capture_contaminated.clear()
    speaker.listening.set()
    try:
        ws = websocket.create_connection(
            url,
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
                            "threshold": args.streaming_vad_threshold,
                            "silence_duration_ms": args.streaming_silence_ms,
                        },
                    },
                }
            )
        )

        def receive_events() -> None:
            while not finished.is_set():
                try:
                    message = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                except Exception as exc:
                    if not finished.is_set():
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
                if event_type == "session.updated":
                    session_ready.set()
                elif event_type == "input_audio_buffer.speech_started":
                    print("[实时ASR] 检测到说话", flush=True)
                elif event_type == "input_audio_buffer.speech_stopped":
                    print("[实时ASR] 检测到句尾", flush=True)
                elif event_type == (
                    "conversation.item.input_audio_transcription.text"
                ):
                    partial = str(event.get("text", "")) + str(
                        event.get("stash", "")
                    )
                    print(
                        f"\r[实时文本] {partial}   ",
                        end="",
                        flush=True,
                    )
                elif event_type == (
                    "conversation.item.input_audio_transcription.completed"
                ):
                    final_text["value"] = str(
                        event.get("transcript", "")
                    ).strip()
                    finished.set()
                elif event_type in ("error", "session.error"):
                    error_text["value"] = json.dumps(
                        event, ensure_ascii=False
                    )
                    finished.set()

        threading.Thread(target=receive_events, daemon=True).start()
        if not session_ready.wait(timeout=3.0):
            raise RuntimeError("实时ASR会话初始化超时")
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
        print("[实时ASR] 请说话", flush=True)
        if recorder.stdout is None:
            raise RuntimeError("无法读取麦克风")
        while (
            not finished.is_set()
            and time.monotonic() - started_at < args.streaming_max_seconds
        ):
            chunk = recorder.stdout.read(3200)
            if len(chunk) != 3200:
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
    except Exception as exc:
        error_text["value"] = str(exc)
    finally:
        speaker.listening.clear()
        if recorder is not None and recorder.poll() is None:
            recorder.terminate()
            try:
                recorder.wait(timeout=1)
            except subprocess.TimeoutExpired:
                recorder.kill()
                recorder.wait()
        if ws is not None:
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
    latency_ms = round((time.monotonic() - started_at) * 1000)
    if speaker.capture_contaminated.is_set():
        return AsrResult(
            AsrStatus.EMPTY_RESULT,
            message="录音期间发生TTS播报，已丢弃",
            diagnostics={"asr_stage": "realtime", "latency_ms": latency_ms},
        )
    if error_text["value"]:
        return AsrResult(
            AsrStatus.API_ERROR,
            message=error_text["value"],
            diagnostics={"asr_stage": "realtime", "latency_ms": latency_ms},
        )
    text = final_text["value"]
    print(f"\n[实时ASR结果] {text or '<empty>'}", flush=True)
    return AsrResult(
        AsrStatus.SUCCESS if text else AsrStatus.EMPTY_RESULT,
        text=text,
        service_status="completed",
        diagnostics={"asr_stage": "realtime", "latency_ms": latency_ms},
    )


def recognize_once(
    args: argparse.Namespace,
    record_path: Path,
    speaker: AssistantSpeaker,
) -> AsrResult:
    if args.streaming_asr:
        result = realtime_asr_once(args, speaker)
        if result.status is AsrStatus.API_ERROR:
            print(f"[实时ASR失败] {result.message}", flush=True)
        elif result.status is AsrStatus.EMPTY_RESULT:
            print(
                f"[实时ASR空结果] {result.message or '未识别到文本'}",
                flush=True,
            )
        return result
    recording = capture_while_listening(args, record_path, speaker)
    print_recording_result(recording, args.debug_asr)
    if recording.status is RecordingStatus.NO_SPEECH:
        return AsrResult(AsrStatus.EMPTY_RESULT, message="未检测到人声")
    result = online_asr(record_path, args.debug_asr)
    print_asr_result(result, record_path)
    return result


def preserve_empty_recording(record_path: Path) -> Path:
    timestamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
    preserved_path = record_path.with_name(
        f"{record_path.stem}_asr_empty_{timestamp}{record_path.suffix}"
    )
    shutil.copy2(record_path, preserved_path)
    return preserved_path


def print_recording_result(result: RecordingResult, debug: bool) -> None:
    if result.status is RecordingStatus.NO_SPEECH:
        details = result.diagnostics
        if details.get("discard_reason") == "tts_played_during_recording":
            print(
                "[录音丢弃] 录音期间发生安全播报，"
                "为避免识别系统自己的声音，将重新监听",
                flush=True,
            )
            return
        print(
            "[录音失败] 未检测到人声；"
            f"峰值RMS={details.get('peak_rms', '-')}, "
            f"检测阈值={details.get('threshold', '-')}。"
            "请使用 --debug-asr 检查音量；若峰值始终接近0，请检查 --mic-device",
            flush=True,
        )
    elif debug:
        print(
            f"[录音成功] {json.dumps(result.diagnostics, ensure_ascii=False)}",
            flush=True,
        )


def print_asr_result(result: AsrResult, record_path: Path) -> None:
    if result.status is AsrStatus.SUCCESS:
        print(f"[ASR成功] {result.text}", flush=True)
        return
    if result.status is AsrStatus.EMPTY_RESULT:
        preserved_path = preserve_empty_recording(record_path)
        print(
            "[ASR空结果] 录音正常，但模型未识别出文本；"
            f"原因={result.diagnostics.get('empty_reason', 'unknown')}；"
            f"时长={result.diagnostics.get('duration_seconds', '-')}秒；"
            f"RMS={result.diagnostics.get('rms', '-')}；"
            f"录音已保留: {preserved_path}；"
            f"可执行 aplay {preserved_path}",
            flush=True,
        )
        return
    print(
        "[ASR接口失败] "
        f"http_status={result.http_status}, status={result.service_status}, "
        f"message={result.message or '-'}, request_id={result.request_id or '-'}",
        flush=True,
    )


def main() -> None:
    args = build_parser().parse_args()
    load_env_file(Path(args.env_file))
    state_path = Path(args.state_json)
    speaker = AssistantSpeaker(
        args.speaker_device,
        Path("/root/rdk_bpu_yolo/assets/audio_cache"),
        state_path,
    )

    if args.text:
        speaker.speak(handle_question(args.text, state_path))
        return

    speaker.speak(
        "导盲系统已启动，正在检查周围环境",
        interrupt_on_danger=False,
    )
    initial_state = read_guide_state(state_path)
    initial_text, initial_danger = vision_broadcast_text(initial_state)
    if not initial_state.get("_vision_available", True):
        speaker.speak("视觉模块正在启动，语音功能已就绪")
    elif initial_danger:
        speaker.speak(initial_text, priority=True)
    else:
        if initial_text:
            speaker.speak(f"当前环境安全，{initial_text}")
        else:
            speaker.speak("当前周围暂未发现危险")
    speaker.speak("语音识别已启动，请说小导小导")

    if not args.no_vision_broadcast:
        threading.Thread(
            target=vision_broadcast_loop,
            args=(
                state_path,
                speaker,
                args.vision_poll_seconds,
                args.vision_cooldown,
            ),
            daemon=True,
            name="vision-broadcast",
        ).start()
        print(
            f"[视觉播报] 已启动，状态文件：{state_path}",
            flush=True,
        )

    record_path = Path(args.record_path)
    print(
        f"语音助手已启动（{SCRIPT_VERSION}），"
        "请先说：小导小导",
        flush=True,
    )
    conversation_until = 0.0
    while True:
        try:
            asr_result = recognize_once(args, record_path, speaker)
            if asr_result.status is not AsrStatus.SUCCESS:
                if args.once:
                    return
                continue
            text = asr_result.text.strip()
            in_conversation = time.monotonic() < conversation_until
            if in_conversation:
                _woke, question = remove_wake_word(text)
            else:
                woke, inline_question = remove_wake_word(text)
                if not woke:
                    if text:
                        print("[唤醒] 未检测到“小导小导”", flush=True)
                    if args.once:
                        return
                    continue
                print("[唤醒] 成功，连续对话已开启", flush=True)
                if args.fast_dialog and inline_question:
                    question = inline_question
                    print(
                        f"[快速对话] 直接执行唤醒句中的问题：{question}",
                        flush=True,
                    )
                else:
                    speaker.speak("我在，请说")
                    asr_result = recognize_once(args, record_path, speaker)
                    if asr_result.status is not AsrStatus.SUCCESS:
                        if args.once:
                            return
                        continue
                    question = asr_result.text.strip()
            if any(
                phrase in question
                for phrase in ("退出对话", "结束对话", "再见", "不用了")
            ):
                conversation_until = 0.0
                speaker.speak("好的，有需要再叫我")
                continue
            if question.strip(" ，。！？!?") in {
                "",
                "嗯",
                "啊",
                "哦",
                "呃",
                "唉",
            }:
                print("[连续对话] 忽略无意义的短语音", flush=True)
                continue
            if question:
                speaker.speak(handle_question(question, state_path))
                conversation_until = (
                    time.monotonic() + args.conversation_timeout
                )
                print(
                    f"[连续对话] {args.conversation_timeout:g}秒内无需再次唤醒",
                    flush=True,
                )
            if args.once:
                return
        except KeyboardInterrupt:
            print("Stopping...")
            return
        except Exception as exc:
            print(f"[语音助手错误] {exc}", flush=True)
            if args.once:
                raise SystemExit(1) from exc
            try:
                time.sleep(1.0)
            except KeyboardInterrupt:
                print("Stopping...")
                return


if __name__ == "__main__":
    main()
