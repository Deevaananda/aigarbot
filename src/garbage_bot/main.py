from __future__ import annotations

import logging
import time
from typing import List, Optional

import cv2

from .camera import CameraStream
from .cloud_verifier import CloudVerifier
from .config import load_settings
from .decision import FusionDecision, fuse_decision
from .local_detector import LocalHybridDetector, estimate_distance_m
from .robot_controller import RobotController
from .types import CloudVerification, Detection


def _pick_target(detections: List[Detection]) -> Optional[Detection]:
    if not detections:
        return None

    def rank(det: Detection) -> float:
        area = det.bbox[2] * det.bbox[3]
        return det.confidence * (1.0 + min(area, 18000) / 18000.0)

    return max(detections, key=rank)


def _draw(frame, detections: List[Detection], target: Optional[Detection], lines: List[str]) -> None:
    for det in detections:
        x, y, w, h = det.bbox
        color = (0, 210, 0) if target is det else (255, 180, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            f"{det.label}:{det.confidence:.2f}/{det.source}",
            (x, max(16, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    y0 = 20
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y0 += 20


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    logger = logging.getLogger("garbage_bot")

    settings = load_settings()
    logger.info("Starting garbage bot with provider=%s", settings.cloud_provider)

    detector = None
    if not settings.cloud_detect_only:
        detector = LocalHybridDetector(settings.local_model_path, settings.local_conf_threshold)
    else:
        logger.info("Cloud-only detection enabled (local detector disabled).")

    verifier = CloudVerifier(settings)
    robot = RobotController(
        simulate=settings.simulate_actuators,
        serial_port=settings.serial_port,
        serial_baud=settings.serial_baud,
        motor_driver=settings.motor_driver,
        motor_pins=(
            settings.motor_ena_pin,
            settings.motor_in1_pin,
            settings.motor_in2_pin,
            settings.motor_in3_pin,
            settings.motor_in4_pin,
            settings.motor_enb_pin,
        ),
        arm_enabled=settings.arm_enabled,
        arm_driver=settings.arm_driver,
        arm_i2c_address=settings.arm_i2c_address,
        arm_channels=(
            settings.arm_base_channel,
            settings.arm_shoulder_channel,
            settings.arm_elbow_channel,
            settings.arm_wrist_pitch_channel,
            settings.arm_wrist_roll_channel,
            settings.arm_gripper_channel,
        ),
        arm_pins=(
            settings.arm_base_pin,
            settings.arm_shoulder_pin,
            settings.arm_elbow_pin,
            settings.arm_wrist_pitch_pin,
            settings.arm_wrist_roll_pin,
            settings.arm_gripper_pin,
        ),
    )

    last_verify_ts = 0.0
    last_detect_ts = 0.0
    last_cloud = CloudVerification(False, False, "none", 0.0, "")
    cooldown_until = 0.0
    prev_target_label = ""
    cached_cloud_detections: List[Detection] = []

    try:
        with CameraStream(
            width=settings.frame_width,
            height=settings.frame_height,
            camera_index=settings.camera_index,
            backend=settings.camera_backend,
        ) as camera:
            while True:
                now = time.time()
                frame = camera.read()

                if settings.cloud_detect_only:
                    if (now - last_detect_ts) >= settings.verify_every_sec:
                        cached_cloud_detections = verifier.detect(frame)
                        last_detect_ts = now
                    detections = cached_cloud_detections
                else:
                    assert detector is not None
                    detections = detector.detect(frame)

                target = _pick_target(detections)

                status = "searching"
                decision = FusionDecision(False, False, 0.0, "no target")
                distance_m = 0.0

                if target is None:
                    robot.scan()
                    last_cloud = CloudVerification(False, False, "none", 0.0, "")
                    prev_target_label = ""
                else:
                    distance_m = estimate_distance_m(target, settings.focal_length_px)

                    if target.label != prev_target_label:
                        last_cloud = CloudVerification(False, False, "none", 0.0, "new target")
                        prev_target_label = target.label

                    if settings.cloud_detect_only:
                        last_cloud = CloudVerification(
                            available=True,
                            is_garbage=True,
                            category=target.label,
                            confidence=target.confidence,
                            reason="cloud-only detection",
                        )
                    else:
                        needs_cloud = (
                            settings.use_cloud
                            and (now - last_verify_ts) >= settings.verify_every_sec
                            and (target.confidence < 0.80 or target.source != "tflite")
                        )

                        if needs_cloud:
                            last_cloud = verifier.verify(frame, target)
                            last_verify_ts = now

                    decision = fuse_decision(target, last_cloud, distance_m, settings)
                    center_x_norm = (target.bbox[0] + target.bbox[2] / 2.0) / frame.shape[1]

                    if now < cooldown_until:
                        robot.stop()
                        status = "cooldown"
                    elif decision.should_pick:
                        status = f"pickup score={decision.score:.2f}"
                        robot.pick_up_sequence()
                        cooldown_until = time.time() + settings.cooldown_sec
                    elif decision.should_track:
                        status = f"tracking score={decision.score:.2f}"
                        robot.align(center_x_norm)
                        robot.approach(distance_m)
                    else:
                        status = f"reject score={decision.score:.2f}"
                        robot.scan()

                if settings.preview:
                    cloud_txt = (
                        f"cloud:{last_cloud.category} {last_cloud.confidence:.2f} "
                        f"avail={last_cloud.available}"
                    )
                    lines = [
                        f"status: {status}",
                        f"distance: {distance_m:.2f}m",
                        f"fusion: {decision.reason}",
                        cloud_txt,
                    ]
                    _draw(frame, detections, target, lines)
                    cv2.imshow("Garbage Bot", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        robot.stop()
        robot.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
