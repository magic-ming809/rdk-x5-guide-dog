from __future__ import annotations

import argparse
import asyncio

from .app import GuideDogApp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RDK X5 guide dog competition demo")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scripted", action="store_true", help="run the scripted competition demo")
    mode.add_argument("--console", action="store_true", help="read simulated voice commands from console")
    mode.add_argument("--ros-detections", action="store_true", help="subscribe to ROS2 YOLO detection topic")
    parser.add_argument("--duration", type=float, default=10.0, help="scripted demo duration in seconds")
    parser.add_argument("--ros-topic", default="/hobot_dnn_detection", help="ROS2 detection topic")
    parser.add_argument("--image-width", type=int, default=640, help="detection image width")
    parser.add_argument("--image-height", type=int, default=640, help="detection image height")
    return parser


async def async_main() -> None:
    args = build_parser().parse_args()
    if args.ros_detections:
        from .ros_bridge import run_ros_detection_bridge

        await asyncio.to_thread(
            run_ros_detection_bridge,
            args.ros_topic,
            args.image_width,
            args.image_height,
        )
        return

    app = GuideDogApp()
    if args.console:
        await app.run_console()
    else:
        await app.run_scripted(args.duration)


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
