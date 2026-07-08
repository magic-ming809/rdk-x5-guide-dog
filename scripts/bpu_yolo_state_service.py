from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2


SCRIPT_VERSION = "1.0.0-rdk-x5-hbm-runtime"

# Common COCO classes used by a guide system. Unknown classes keep the label
# from the official Model Zoo class-name file.
COCO_ZH = {
    0: "行人",
    1: "自行车",
    2: "汽车",
    3: "摩托车",
    5: "公交车",
    7: "卡车",
    9: "交通灯",
    11: "消防栓",
    13: "停车标志",
    14: "长椅",
    24: "背包",
    26: "手提包",
    28: "行李箱",
    39: "水瓶",
    56: "椅子",
    57: "沙发",
    58: "盆栽",
    60: "餐桌",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RDK-X5 BPU YOLO camera service for the guide assistant."
    )
    parser.add_argument(
        "--model-zoo-root",
        default="/root/rdk_model_zoo",
        help="D-Robotics rdk_model_zoo (rdk_x5 branch) root",
    )
    parser.add_argument("--model-path", required=True, help="RDK-X5 .bin model")
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--score-thres", type=float, default=0.35)
    parser.add_argument("--nms-thres", type=float, default=0.70)
    parser.add_argument("--classes-num", type=int, default=80)
    parser.add_argument("--reg", type=int, default=16)
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument("--bpu-core", type=int, default=0)
    parser.add_argument(
        "--state-json", default="/tmp/guide_dog_state.json"
    )
    parser.add_argument(
        "--label-file",
        default="",
        help="Optional class-name file; defaults to Model Zoo COCO labels",
    )
    parser.add_argument("--show", action="store_true")
    return parser


def load_model_zoo(args: argparse.Namespace):
    root = Path(args.model_zoo_root).resolve()
    runtime_dir = (
        root
        / "samples"
        / "vision"
        / "ultralytics_yolo"
        / "runtime"
        / "python"
    )
    if not runtime_dir.exists():
        raise RuntimeError(
            f"找不到官方YOLO运行目录: {runtime_dir}；"
            "请使用rdk_model_zoo的rdk_x5分支"
        )
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(runtime_dir))
    try:
        from ultralytics_yolo_det import (
            UltralyticsYOLODetect,
            UltralyticsYOLODetectConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "无法导入D-Robotics官方BPU YOLO运行模块"
        ) from exc

    config = UltralyticsYOLODetectConfig(
        model_path=str(Path(args.model_path).resolve()),
        classes_num=args.classes_num,
        score_thres=args.score_thres,
        nms_thres=args.nms_thres,
        reg=args.reg,
        resize_type=1,
        strides=[int(value) for value in args.strides.split(",")],
    )
    model = UltralyticsYOLODetect(config)
    model.set_scheduling_params(priority=0, bpu_cores=[args.bpu_core])
    return model, root


def load_labels(args: argparse.Namespace, root: Path) -> list[str]:
    label_path = (
        Path(args.label_file)
        if args.label_file
        else root / "datasets" / "coco" / "coco_classes.names"
    )
    if not label_path.exists():
        return []
    return [
        line.strip()
        for line in label_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def direction_for(center_x: float, width: int) -> str:
    ratio = center_x / max(1, width)
    if ratio < 0.35:
        return "左前方"
    if ratio > 0.65:
        return "右前方"
    return "正前方"


def region_overlap(
    x1: float,
    x2: float,
    region_left: float,
    region_right: float,
) -> float:
    return max(0.0, min(x2, region_right) - max(x1, region_left))


def build_state(
    boxes,
    scores,
    class_ids,
    labels: list[str],
    width: int,
    height: int,
) -> dict:
    region_width = width / 3.0
    occupancy = {"left": 0.0, "center": 0.0, "right": 0.0}
    region_bounds = {
        "left": (0.0, region_width),
        "center": (region_width, region_width * 2),
        "right": (region_width * 2, float(width)),
    }
    objects: list[dict] = []
    danger_objects: list[dict] = []

    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = (float(value) for value in box[:4])
        class_id = int(class_id)
        score = float(score)
        box_width = max(0.0, x2 - x1)
        box_height = max(0.0, y2 - y1)
        area_ratio = box_width * box_height / max(1.0, width * height)
        height_ratio = box_height / max(1.0, height)
        direction = direction_for((x1 + x2) / 2.0, width)
        label = COCO_ZH.get(
            class_id,
            labels[class_id]
            if 0 <= class_id < len(labels)
            else f"目标{class_id}",
        )
        risk = min(
            1.0,
            height_ratio * 1.5
            + area_ratio * 2.0
            + (0.20 if direction == "正前方" else 0.0),
        )
        item = {
            "class_id": class_id,
            "label_zh": label,
            "direction": direction,
            "confidence": round(score, 3),
            "risk": round(risk, 3),
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
        }
        objects.append(item)
        if direction == "正前方" and (
            height_ratio >= 0.25 or area_ratio >= 0.08
        ):
            danger_objects.append(item)

        for name, (region_left, region_right) in region_bounds.items():
            overlap_width = region_overlap(
                x1, x2, region_left, region_right
            )
            overlap_area = overlap_width * box_height
            region_area = region_width * height
            occupancy[name] += overlap_area / max(1.0, region_area)

    for name in occupancy:
        occupancy[name] = round(min(1.0, occupancy[name]), 3)
    objects.sort(key=lambda item: item["risk"], reverse=True)
    safe = not danger_objects
    if danger_objects:
        primary = max(danger_objects, key=lambda item: item["risk"])
        message = f"危险，正前方有{primary['label_zh']}，请立即停下"
    elif objects:
        primary = objects[0]
        message = (
            f"注意，{primary['direction']}有{primary['label_zh']}"
        )
    else:
        message = "当前未检测到明显障碍"
    return {
        "version": 1,
        "source": "rdk-x5-bpu-yolo",
        "timestamp": time.time(),
        "safe": safe,
        "message": message,
        "objects": objects[:10],
        "occupancy": occupancy,
    }


def atomic_write_json(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(state, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def main() -> None:
    args = build_parser().parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists() or model_path.suffix != ".bin":
        raise SystemExit("--model-path必须指向RDK-X5的.bin模型")
    model, root = load_model_zoo(args)
    labels = load_labels(args, root)
    camera_source: int | str = (
        int(args.camera) if args.camera.isdigit() else args.camera
    )
    camera = cv2.VideoCapture(camera_source)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise SystemExit(f"无法打开摄像头: {args.camera}")

    state_path = Path(args.state_json)
    frame_period = 1.0 / max(0.5, args.fps)
    print(
        f"BPU YOLO状态服务已启动（{SCRIPT_VERSION}），"
        f"model={model_path}, state={state_path}",
        flush=True,
    )
    try:
        while True:
            started = time.monotonic()
            ok, frame = camera.read()
            if not ok:
                time.sleep(0.1)
                continue
            boxes, scores, class_ids = model.predict(frame)
            height, width = frame.shape[:2]
            state = build_state(
                boxes, scores, class_ids, labels, width, height
            )
            atomic_write_json(state_path, state)
            print(
                f"\r[BPU] objects={len(state['objects'])}, "
                f"safe={state['safe']}, "
                f"message={state['message']}      ",
                end="",
                flush=True,
            )
            if args.show:
                for item in state["objects"]:
                    x1, y1, x2, y2 = item["bbox"]
                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2), (0, 0, 255), 2
                    )
                    cv2.putText(
                        frame,
                        f"{item['class_id']} {item['confidence']:.2f}",
                        (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                cv2.imshow("RDK-X5 BPU YOLO", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            remaining = frame_period - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
