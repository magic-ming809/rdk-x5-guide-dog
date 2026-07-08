#!/bin/bash
set -e

PROJECT=/root/rdk_bpu_yolo
UNIT_SOURCE="$PROJECT/systemd"

test -f "$PROJECT/scripts/bpu_yolov8_guide.py"
test -f "$PROJECT/scripts/voice_qwen_assistant.py"
test -f "$PROJECT/scripts/wait_for_vision.sh"
test -f "$UNIT_SOURCE/rdk-bpu-yolo.service"
test -f "$UNIT_SOURCE/rdk-bpu-yolo.timer"
test -f "$UNIT_SOURCE/rdk-guide-voice.service"

install -m 0644 "$UNIT_SOURCE/rdk-bpu-yolo.service" /etc/systemd/system/
install -m 0644 "$UNIT_SOURCE/rdk-bpu-yolo.timer" /etc/systemd/system/
install -m 0644 "$UNIT_SOURCE/rdk-guide-voice.service" /etc/systemd/system/
chmod 0755 "$PROJECT/scripts/wait_for_vision.sh"

systemctl daemon-reload
systemctl disable rdk-bpu-yolo.service 2>/dev/null || true
systemctl enable rdk-bpu-yolo.timer rdk-guide-voice.service

# Stop copies previously launched by hand/nohup so they do not occupy the
# camera, microphone, or speaker when systemd takes ownership.
pkill -f "scripts/bpu_yolov8_guide.py" 2>/dev/null || true
pkill -f "scripts/voice_qwen_assistant.py" 2>/dev/null || true
sleep 1

systemctl restart rdk-bpu-yolo.timer
systemctl restart rdk-guide-voice.service

echo
echo "RDK导盲系统开机自启动已安装。"
systemctl --no-pager --full status rdk-bpu-yolo.timer || true
systemctl --no-pager --full status rdk-guide-voice.service || true
