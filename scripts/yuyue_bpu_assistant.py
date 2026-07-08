from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time

import dashscope
import requests
from aliyunsdkcore.client import AcsClient
from aliyunsdkcore.request import CommonRequest
from dashscope import Generation

try:
    import rclpy
    from ai_msgs.msg import PerceptionTargets
    from rclpy.node import Node
except ImportError:
    rclpy = None
    PerceptionTargets = None
    Node = object


def load_local_env(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            os.environ.setdefault(key, value)


load_local_env()


# ==================== Config ====================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-turbo")

ALIYUN_ACCESS_KEY_ID = os.getenv("ALIYUN_ACCESS_KEY_ID", "")
ALIYUN_ACCESS_KEY_SECRET = os.getenv("ALIYUN_ACCESS_KEY_SECRET", "")
ALIYUN_APPKEY = os.getenv("ALIYUN_APPKEY", "")

AUDIO_DEVICE = os.getenv("AUDIO_DEVICE", "plughw:0,0")
FALLBACK_AUDIO_DEVICES = tuple(
    device.strip()
    for device in os.getenv("FALLBACK_AUDIO_DEVICES", "plughw:1,0,hw:1,0,default").split(",")
    if device.strip()
)
RECORD_SECONDS = int(os.getenv("RECORD_SECONDS", "3"))
TTS_VOICE = os.getenv("TTS_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_VOLUME = float(os.getenv("TTS_VOLUME", "0.2"))

IMAGE_WIDTH = int(os.getenv("IMAGE_WIDTH", "640"))
IMAGE_HEIGHT = int(os.getenv("IMAGE_HEIGHT", "640"))
ROS_DETECTION_TOPIC = os.getenv("ROS_DETECTION_TOPIC", "/hobot_dnn_detection")

REALERT_INTERVAL = float(os.getenv("REALERT_INTERVAL", "5"))
SAFE_CLEAR_FRAMES = int(os.getenv("SAFE_CLEAR_FRAMES", "3"))
STATIC_IP = os.getenv("STATIC_IP", "192.168.31.92")
START_PORT = int(os.getenv("START_PORT", "5000"))
WAKE_WORD = os.getenv("WAKE_WORD", "雨阅姐姐")

GUIDE_CLASSES = {
    "person": "行人",
    "bicycle": "自行车",
    "car": "汽车",
    "motorcycle": "摩托车",
    "motorbike": "摩托车",
    "bus": "公交车",
    "truck": "卡车",
    "bench": "长椅",
    "chair": "椅子",
    "couch": "沙发",
    "potted plant": "盆栽",
    "traffic light": "红绿灯",
    "stop sign": "停车标志",
}

DANGER_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "motorbike",
    "bus",
    "truck",
    "bench",
    "chair",
    "couch",
    "potted plant",
}

os.environ["ALSA_LOG_LEVEL"] = "error"
os.environ["PYTHONWARNINGS"] = "ignore"
if DASHSCOPE_API_KEY:
    dashscope.api_key = DASHSCOPE_API_KEY

speak_lock = threading.Lock()
listen_lock = threading.Lock()
stop_event = threading.Event()
chat_mode = False
test_trigger = False
last_alert = ""
last_alert_time = 0.0
clear_frames = 0


# ==================== Helpers ====================
def find_free_port(start_port: int) -> int:
    for port in range(start_port, start_port + 10):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(("127.0.0.1", port))
            sock.close()
            if result != 0:
                return port
        except OSError:
            continue
    return start_port


def run_quiet(command: list[str]) -> None:
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def record_wav(path: str, seconds: int) -> bool:
    devices = []
    for device in (AUDIO_DEVICE, *FALLBACK_AUDIO_DEVICES):
        if device not in devices:
            devices.append(device)

    for device in devices:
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
            path,
        ]
        print(f"尝试录音设备: {device}", flush=True)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if os.path.exists(path) and os.path.getsize(path) >= 1000:
            print(f"录音设备可用: {device}", flush=True)
            return True
        if os.path.exists(path):
            os.remove(path)
        error = result.stderr.strip()
        if error:
            print(f"录音设备 {device} 失败: {error}", flush=True)
    return False


def speak(text: str) -> None:
    try:
        with speak_lock:
            print(f"\n雨阅姐姐：{text}", flush=True)
            run_quiet(
                [
                    "edge-tts",
                    "--text",
                    text,
                    "--voice",
                    TTS_VOICE,
                    "--write-media",
                    "temp.mp3",
                ]
            )
            run_quiet(
                [
                    "ffmpeg",
                    "-i",
                    "temp.mp3",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "temp.wav",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                ]
            )
            run_quiet(
                [
                    "ffmpeg",
                    "-i",
                    "temp.wav",
                    "-filter:a",
                    f"volume={TTS_VOLUME}",
                    "temp_vol.wav",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                ]
            )
            play_file = "temp_vol.wav" if os.path.exists("temp_vol.wav") else "temp.wav"
            run_quiet(["aplay", "-D", AUDIO_DEVICE, play_file, "-q"])
            time.sleep(0.2)
            for path in ("temp.mp3", "temp.wav", "temp_vol.wav"):
                if os.path.exists(path):
                    os.remove(path)
    except Exception as exc:
        print(f"播报错误: {exc}", flush=True)


# ==================== ASR / Chat ====================
def require_env(name: str) -> bool:
    if os.getenv(name):
        return True
    print(f"缺少环境变量: {name}", flush=True)
    return False


def get_aliyun_token() -> dict:
    client = AcsClient(ALIYUN_ACCESS_KEY_ID, ALIYUN_ACCESS_KEY_SECRET, "cn-shanghai")
    request = CommonRequest()
    request.set_accept_format("json")
    request.set_domain("nls-meta.cn-shanghai.aliyuncs.com")
    request.set_method("POST")
    request.set_protocol_type("https")
    request.set_version("2019-02-28")
    request.set_action_name("CreateToken")
    response = client.do_action_with_exception(request)
    return json.loads(response)


def listen(record_seconds: int = 3) -> str:
    if not (
        require_env("ALIYUN_ACCESS_KEY_ID")
        and require_env("ALIYUN_ACCESS_KEY_SECRET")
        and require_env("ALIYUN_APPKEY")
    ):
        return ""
    try:
        with listen_lock:
            print(f"\n开始录音 {record_seconds} 秒...", flush=True)
            if not record_wav("test.wav", record_seconds):
                print("录音失败或录音文件太小", flush=True)
                return ""

            token_info = get_aliyun_token()
            token = token_info["Token"]["Id"]
            url = "https://nls-gateway-cn-shanghai.aliyuncs.com/stream/v1/asr"
            headers = {
                "X-NLS-Token": token,
                "Content-Type": "application/octet-stream",
            }
            params = {
                "appkey": ALIYUN_APPKEY,
                "format": "wav",
                "sample_rate": 16000,
                "enable_punctuation_prediction": True,
                "enable_inverse_text_normalization": True,
            }
            with open("test.wav", "rb") as file:
                response = requests.post(url, headers=headers, params=params, data=file.read(), timeout=15)
            result = json.loads(response.text)
            if result.get("status") == 20000000:
                text = result.get("result", "").strip()
                print(f"识别结果: {text}", flush=True)
                return text
            print(f"识别失败: {result}", flush=True)
            return ""
    except Exception as exc:
        print(f"识别错误: {exc}", flush=True)
        return ""
    finally:
        if os.path.exists("test.wav"):
            os.remove("test.wav")


def qwen_chat(prompt: str) -> str:
    if not require_env("DASHSCOPE_API_KEY"):
        return "还没有配置大模型密钥"
    try:
        messages = [
            {
                "role": "system",
                "content": "你是雨阅姐姐，一个智能导盲助手，回答要简洁明了，口语化，不超过50个字。",
            },
            {"role": "user", "content": prompt},
        ]
        response = Generation.call(
            model=QWEN_MODEL,
            messages=messages,
            result_format="message",
            max_tokens=150,
            temperature=0.7,
            timeout=10,
        )
        if response.status_code == 200:
            return response.output.choices[0].message.content
        print(f"千问API错误: {response.status_code}", flush=True)
        return "抱歉，我现在有点忙"
    except Exception as exc:
        print(f"千问调用异常: {exc}", flush=True)
        return "抱歉，网络有点问题"


def chat_thread() -> None:
    global chat_mode, test_trigger
    print(f"\n语音唤醒已开启，唤醒词：{WAKE_WORD}", flush=True)
    while not stop_event.is_set():
        try:
            if test_trigger:
                test_trigger = False
                listen(3)
                continue
            if not chat_mode:
                text = listen(3)
                if text and any(key in text for key in ("雨", "阅", "姐", "姐姐", "雨阅")):
                    chat_mode = True
                    speak("我在，请问有什么可以帮你的？")
            else:
                text = listen(5)
                if text:
                    if any(key in text for key in ("退出", "再见", "好了")):
                        chat_mode = False
                        speak("好的，有需要再叫我")
                    else:
                        speak(qwen_chat(text))
            time.sleep(0.2)
        except Exception as exc:
            print(f"对话线程错误: {exc}", flush=True)
            time.sleep(1)


def keyboard_listener() -> None:
    global test_trigger
    try:
        import sys
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        while not stop_event.is_set():
            if sys.stdin.read(1) == "\x14":
                test_trigger = True
            time.sleep(0.01)
    except Exception:
        return
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        except Exception:
            pass


def test_mic() -> bool:
    print(f"\n测试录音 {RECORD_SECONDS} 秒...", flush=True)
    if record_wav("test_mic.wav", RECORD_SECONDS):
        size = os.path.getsize("test_mic.wav")
        os.remove("test_mic.wav")
        print(f"录音测试通过: {size} bytes", flush=True)
        return True
    print("录音测试失败", flush=True)
    return False


# ==================== BPU YOLO ROS Detection ====================
def direction_from_rect(x_offset: int, width: int) -> str:
    center_x = x_offset + width / 2
    if center_x < IMAGE_WIDTH / 3:
        return "左前方"
    if center_x > IMAGE_WIDTH * 2 / 3:
        return "右前方"
    return "正前方"


def normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", " ")


def label_zh(label: str) -> str:
    return GUIDE_CLASSES.get(normalize_label(label), "障碍物")


def choose_alert_from_message(message: object) -> str:
    global clear_frames
    best = None
    for target in getattr(message, "targets", []):
        for roi in getattr(target, "rois", []):
            label = normalize_label(str(getattr(roi, "type", "")))
            if label not in DANGER_CLASSES:
                continue
            rect = getattr(roi, "rect", None)
            if rect is None:
                continue
            confidence = float(getattr(roi, "confidence", 0.0))
            width = int(getattr(rect, "width", 0))
            height = int(getattr(rect, "height", 0))
            x_offset = int(getattr(rect, "x_offset", 0))
            area = width * height
            direction = direction_from_rect(x_offset, width)
            score = area * max(confidence, 0.01)
            item = (score, label, direction, height, confidence)
            if best is None or item > best:
                best = item

    if best is None:
        clear_frames += 1
        if clear_frames >= SAFE_CLEAR_FRAMES:
            return "前方已安全，可以继续前进"
        return ""

    clear_frames = 0
    _, label, direction, height, confidence = best
    name = label_zh(label)
    if direction == "正前方":
        return f"危险！正前方有{name}，请立刻停下"
    return f"注意，{direction}有{name}，请绕行"


def maybe_speak_alert(alert: str) -> None:
    global last_alert, last_alert_time
    if not alert:
        return
    now = time.time()
    if alert != last_alert or now - last_alert_time > REALERT_INTERVAL:
        last_alert = alert
        last_alert_time = now
        speak(alert)


class DetectionNode(Node):
    def __init__(self) -> None:
        super().__init__("yuyue_bpu_assistant")
        self.create_subscription(PerceptionTargets, ROS_DETECTION_TOPIC, self.on_detection, 10)
        self.get_logger().info(f"Listening to {ROS_DETECTION_TOPIC}")

    def on_detection(self, message: object) -> None:
        maybe_speak_alert(choose_alert_from_message(message))


def ros_detection_thread() -> None:
    if rclpy is None or PerceptionTargets is None:
        print("无法导入 rclpy/ai_msgs。请先运行：source /opt/tros/humble/setup.bash", flush=True)
        stop_event.set()
        return
    rclpy.init()
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except Exception as exc:
        print(f"ROS检测线程错误: {exc}", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


# ==================== Main ====================
if __name__ == "__main__":
    print("=" * 60)
    print("雨阅姐姐 BPU 导盲助手启动中...")
    print("=" * 60)
    print(f"检测话题: {ROS_DETECTION_TOPIC}")
    print("请先在另一个终端启动官方 dnn_node_example，确保 /hobot_dnn_detection 有数据。")
    test_mic()
    flask_port = find_free_port(START_PORT)
    print(f"预留视频端口: http://{STATIC_IP}:{flask_port}/video")

    threading.Thread(target=ros_detection_thread, daemon=True).start()
    threading.Thread(target=chat_thread, daemon=True).start()
    threading.Thread(target=keyboard_listener, daemon=True).start()

    speak("你好，我是雨阅姐姐，BPU导盲助手已启动。喊我雨阅姐姐就可以和我对话")
    print("强制测试：按 Ctrl+T 立刻触发一次语音识别")
    print("Ctrl+C 退出程序\n")

    try:
        while not stop_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n退出程序...", flush=True)
        stop_event.set()
        print("退出成功", flush=True)
