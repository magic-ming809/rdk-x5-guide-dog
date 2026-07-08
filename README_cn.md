# RDK-X5 导盲机器人语音视觉系统

本项目是一个运行在 RDK-X5 开发板上的导盲辅助系统，主要用于完成前方环境识别、障碍物检测、语音唤醒、实时语音识别、智能问答和语音播报。

系统整体由两部分组成：

1. 视觉检测模块：使用 RDK-X5 的 BPU 加速运行 YOLOv8，检测前方物体和障碍物。
2. 语音交互模块：使用实时 ASR 识别用户语音，通过 Qwen 进行语义理解，并通过 TTS 进行语音播报。

本项目默认使用 YOLOv8 BPU 模型，不使用 YOLO11，也不是 CPU 推理。

---

## 一、项目功能

### 1. 前方环境检测

系统通过 RDK-X5 摄像头采集画面，使用 BPU YOLOv8 模型检测前方目标，例如：

- 人
- 车辆
- 椅子
- 桌子
- 障碍物
- 其他 YOLO 可识别目标

检测结果会被转换成导盲系统需要的状态信息，例如：

- 前方是否安全
- 左侧是否可通行
- 右侧是否可通行
- 中间是否有障碍
- 当前识别到的主要物体

视觉状态会写入：

```text
/tmp/guide_dog_state.json
```

语音助手会读取这个文件，并根据里面的状态进行播报。

---

### 2. 语音唤醒

系统支持“小导小导”唤醒。

由于 ASR 可能会把“小导小导”识别成：

```text
小岛小岛
小道小道
小度小度
```

所以代码中做了容错处理，尽量保证唤醒成功。

示例：

```text
用户：小导小导，前方有什么？
系统：目前没有识别到明显障碍。
```

---

### 3. 连续对话

第一次唤醒成功后，系统会进入连续对话模式。

在短时间内再次提问时，不需要重复说“小导小导”。

示例：

```text
用户：小导小导，前方有什么？
系统：前方暂时安全。

用户：一加一等于几？
系统：一加一等于二。
```

---

### 4. 实时语音识别

语音识别支持实时 ASR 模式。

相比普通录音后再识别，实时 ASR 可以在用户说话时就开始返回文本，降低语音交互延迟。

启动参数：

```bash
--streaming-asr
```

---

### 5. 快速对话模式

系统支持快速对话模式。

如果用户直接说：

```text
小导小导，前方有什么？
```

系统会在唤醒后立即提取后半句“前方有什么”，并直接回答，不需要再次等待用户说话。

启动参数：

```bash
--fast-dialog
```

---

### 6. TTS 语音播报

系统支持语音播报，包括：

- 开机提示
- 视觉状态提示
- 危险提醒
- Qwen 回答播报
- 语音识别状态提示

在危险情况下，可以提高播报优先级，让系统更快提醒用户。

---

## 二、项目文件说明

当前仓库核心文件如下：

```text
README_cn.md
.gitignore
bpu_yolov8_guide.py
voice_qwen_assistant.py
bpu_safety_speaker.py
```

### 1. bpu_yolov8_guide.py

这是视觉检测主程序。

主要作用：

- 调用 RDK-X5 BPU
- 加载 YOLOv8 BPU 模型
- 读取摄像头图像
- 执行目标检测
- 计算前方危险程度
- 生成导盲状态文件 `/tmp/guide_dog_state.json`

常用启动方式：

```bash
python3 bpu_yolov8_guide.py --no-speech
```

其中：

```text
--no-speech
```

表示视觉程序只负责检测和写状态，不直接播报语音。语音播报交给 `voice_qwen_assistant.py` 统一处理。

---

### 2. voice_qwen_assistant.py

这是语音助手主程序。

主要作用：

- 读取视觉状态文件
- 开机播报当前环境状态
- 监听麦克风输入
- 进行 VAD 语音检测
- 使用实时 ASR 识别语音
- 检测“小导小导”唤醒词
- 支持连续对话
- 调用 Qwen 生成回答
- 调用 TTS 播报回答
- 根据视觉状态进行环境播报

常用启动方式：

```bash
python3 voice_qwen_assistant.py --state-json /tmp/guide_dog_state.json --streaming-asr --fast-dialog
```

参数说明：

```text
--state-json /tmp/guide_dog_state.json
```

指定视觉状态文件路径。

```text
--streaming-asr
```

启用实时语音识别。

```text
--fast-dialog
```

启用快速对话模式。

---

### 3. bpu_safety_speaker.py

这是语音播报和安全提示相关工具文件。

主要作用：

- 封装 TTS 播报
- 管理语音缓存
- 播放提示音频
- 控制播报优先级
- 避免多个语音同时播放造成冲突

如果删除这个文件，`bpu_yolov8_guide.py` 或 `voice_qwen_assistant.py` 可能无法正常运行。

---

### 4. .gitignore

这是 Git 忽略规则文件，用来防止敏感文件或无关文件被上传到 GitHub。

需要忽略的内容包括：

```text
.env
*.env
*.key
*.pem
*.bin
*.wav
*.mp3
*.nv12
*.log
__pycache__/
assets/audio_cache/
```

特别注意：

```text
.env
```

必须加入 `.gitignore`，不能上传到 GitHub。

---

## 三、系统整体运行逻辑

系统整体结构如下：

```text
摄像头
  ↓
bpu_yolov8_guide.py
  ↓
YOLOv8 BPU 推理
  ↓
生成 /tmp/guide_dog_state.json
  ↓
voice_qwen_assistant.py 读取视觉状态
  ↓
实时 ASR 识别用户语音
  ↓
Qwen 生成回答
  ↓
TTS 语音播报
```

可以简单理解为：

```text
bpu_yolov8_guide.py = 眼睛
voice_qwen_assistant.py = 耳朵 + 嘴巴 + 大脑
bpu_safety_speaker.py = 语音播报工具
```

---

## 四、运行环境

### 硬件环境

- RDK-X5 开发板
- 摄像头设备
- 麦克风
- 扬声器
- 网络连接

### 默认摄像头

项目默认使用：

```text
/dev/video8
```

如果摄像头设备不同，需要在代码或启动参数中修改。

### 默认模型

项目默认使用 RDK-X5 上的 YOLOv8 BPU 模型：

```text
/opt/hobot/model/x5/basic/yolov8_640x640_nv12.bin
```

注意：

模型 `.bin` 文件不建议上传到 GitHub。

---

## 五、主要依赖库

### Python 标准库

代码中使用了以下 Python 标准库：

```text
argparse
json
os
sys
time
math
wave
base64
shutil
threading
subprocess
statistics
pathlib
collections
dataclasses
enum
array
```

这些库用于：

- 参数解析
- 文件读写
- JSON 状态保存
- 调用系统命令
- 音频处理
- 多线程
- 语音状态管理

---

### 第三方 Python 库

项目主要使用以下第三方库：

```text
opencv-python / cv2
numpy
requests
dashscope
websocket-client
aliyun-python-sdk-core
```

作用说明：

| 库 | 作用 |
|---|---|
| `cv2` | 图像读取、图像处理、预览图保存 |
| `numpy` | 图像数组处理、模型输入输出处理 |
| `requests` | HTTP 请求，用于部分 API 调用 |
| `dashscope` | 调用阿里云 DashScope / Qwen 模型 |
| `websocket-client` | 实时 ASR WebSocket 通信 |
| `aliyun-python-sdk-core` | 获取或管理阿里云相关 Token |

安装示例：

```bash
python3 -m pip install opencv-python numpy requests dashscope websocket-client aliyun-python-sdk-core
```

如果 RDK-X5 已经预装部分库，可以不重复安装。

---

### RDK / Horizon 相关依赖

视觉检测依赖 RDK-X5 的 BPU 推理环境。

常见相关组件包括：

```text
hobot runtime
hobot dnn
horizon model zoo
ultralytics_yolo_det
```

其中：

```text
ultralytics_yolo_det
```

用于加载和运行 RDK 模型仓库中的 YOLOv8 BPU 推理代码。

---

### 系统命令依赖

项目还会调用 Linux 系统命令：

```text
arecord
aplay
ffmpeg
v4l2-ctl
```

作用说明：

| 命令 | 作用 |
|---|---|
| `arecord` | 麦克风录音 |
| `aplay` | 播放 WAV 音频 |
| `ffmpeg` | 音频格式转换 |
| `v4l2-ctl` | 摄像头设备检测和调试 |

---

## 六、环境变量配置

项目需要配置 API Key，但不要直接写进代码，也不要上传到 GitHub。

建议在 RDK-X5 上创建 `.env` 文件，内容类似：

```text
DASHSCOPE_API_KEY=你的DashScopeKey
ALIYUN_ACCESS_KEY_ID=你的AccessKeyId
ALIYUN_ACCESS_KEY_SECRET=你的AccessKeySecret
```

注意：

```text
.env
```

必须加入 `.gitignore`，不能上传到 GitHub。

---

## 七、启动方式

### 1. 启动视觉检测

```bash
cd /root/rdk_bpu_yolo
python3 bpu_yolov8_guide.py --no-speech
```

如果运行正常，会看到类似输出：

```text
BPU YOLO导盲服务
Camera: /dev/video8
Model: /opt/hobot/model/x5/basic/yolov8_640x640_nv12.bin
[STATUS] fps=28.0, objects=none
```

同时会生成：

```text
/tmp/guide_dog_state.json
```

---

### 2. 启动语音助手

另开一个终端执行：

```bash
cd /root/rdk_bpu_yolo
python3 voice_qwen_assistant.py --state-json /tmp/guide_dog_state.json --streaming-asr --fast-dialog
```

启动后会听到语音提示：

```text
导盲系统已启动，正在检查周围环境
语音识别已启动，请说小导小导
```

---

## 八、测试方法

### 1. 测试视觉状态

```bash
cat /tmp/guide_dog_state.json
```

正常情况下会看到类似：

```json
{
  "timestamp": 1783346336.6249256,
  "safe": true,
  "message": "前方暂时安全",
  "objects": [],
  "occupancy": {
    "left": 0.0,
    "center": 0.0,
    "right": 0.0
  }
}
```

---

### 2. 测试语音唤醒

对麦克风说：

```text
小导小导，前方有什么？
```

系统应该回答当前视觉状态。

---

### 3. 测试连续对话

第一次唤醒后，在短时间内继续说：

```text
一加一等于几？
```

系统应该不需要再次唤醒，直接回答。

---

## 九、常见问题

### 1. 显示视觉未连接

检查视觉程序是否运行：

```bash
pgrep -af bpu_yolov8_guide
```

检查状态文件是否存在：

```bash
cat /tmp/guide_dog_state.json
```

如果文件不存在，说明视觉程序没有正常写入状态。

---

### 2. YOLO 检测不到物体

检查摄像头设备：

```bash
v4l2-ctl --list-devices
```

检查 `/dev/video8` 是否可用。

也可以运行视觉程序查看 FPS：

```bash
python3 bpu_yolov8_guide.py --no-speech
```

如果 FPS 正常但 objects 一直是 none，可能是：

- 摄像头画面没有目标
- 模型类别不包含当前物体
- 置信度阈值过高
- 摄像头方向或曝光异常

---

### 3. 语音识别慢

建议使用：

```bash
--streaming-asr --fast-dialog
```

这样可以减少等待时间。

---

### 4. GitHub 推送被拦截

如果 GitHub 提示发现 AccessKey 或 Secret，说明 `.env` 被提交进 Git 历史了。

解决方法：

1. 删除 `.env`
2. 确认 `.gitignore` 忽略 `.env`
3. 重新创建干净 Git 历史
4. 重新推送
5. 去阿里云控制台禁用已经泄露的 AccessKey

---

## 十、安全说明

本项目是导盲辅助系统实验项目，不能完全替代专业导盲设备或人工判断。

在实际使用中，需要注意：

- 摄像头可能漏检
- ASR 可能识别错误
- 网络异常会影响 Qwen 和 ASR
- TTS 播报可能有延迟
- BPU 模型检测结果可能受光照、角度和遮挡影响

请在安全环境中测试后再进行实际使用。

---

## 十一、项目状态

当前项目已经实现：

- BPU YOLOv8 视觉检测
- 实时 ASR
- 小导小导唤醒
- 连续对话
- Qwen 问答
- TTS 播报
- 视觉状态读取
- 前方安全状态播报

后续可继续优化：

- 更稳定的事件驱动播报
- 更高优先级的危险打断
- 更快的 ASR 流式响应
- 更精确的距离估计
- 更完善的开机自启动管理
