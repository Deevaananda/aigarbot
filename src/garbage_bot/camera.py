from __future__ import annotations

import time
from typing import List

import cv2


class CameraStream:
    def __init__(
        self,
        width: int,
        height: int,
        camera_index: int = 0,
        backend: str = "auto",
    ) -> None:
        self.width = width
        self.height = height
        self.camera_index = camera_index
        self.backend = backend.strip().lower()

        self._picam2 = None
        self._capture = None

    @staticmethod
    def _api_name(api_id: int) -> str:
        if api_id == cv2.CAP_V4L2:
            return "v4l2"
        return "default"

    def _configure_capture(self, capture) -> None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # Many cheap modules are more stable when MJPG is requested explicitly.
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def _read_with_retry(self, capture, attempts: int = 24, delay_s: float = 0.05) -> bool:
        for _ in range(attempts):
            ok, frame = capture.read()
            if ok and frame is not None and frame.size > 0:
                return True
            time.sleep(delay_s)
        return False

    def _try_start_opencv(self) -> List[str]:
        errors: List[str] = []

        if self.backend == "opencv_v4l2":
            api_candidates = [cv2.CAP_V4L2]
        elif self.backend == "opencv":
            api_candidates = [cv2.CAP_ANY]
        else:
            api_candidates = [cv2.CAP_V4L2, cv2.CAP_ANY]

        index_candidates = [self.camera_index]
        if self.backend == "auto":
            for idx in (0, 1, 2):
                if idx not in index_candidates:
                    index_candidates.append(idx)

        for api in api_candidates:
            for index in index_candidates:
                if api == cv2.CAP_ANY:
                    capture = cv2.VideoCapture(index)
                else:
                    capture = cv2.VideoCapture(index, api)

                if not capture.isOpened():
                    errors.append(f"opencv[{self._api_name(api)}] index={index}: open failed")
                    capture.release()
                    continue

                self._configure_capture(capture)
                if self._read_with_retry(capture):
                    self._capture = capture
                    return errors

                errors.append(f"opencv[{self._api_name(api)}] index={index}: no frames")
                capture.release()

        return errors

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        errors: List[str] = []

        if self.backend in {"auto", "picamera2"}:
            self._try_start_picamera2()
            if self._picam2 is not None:
                return

            if self.backend == "picamera2":
                raise RuntimeError("CAMERA_BACKEND=picamera2 selected, but Picamera2 failed to start.")

        if self.backend not in {"auto", "opencv", "opencv_v4l2", "picamera2"}:
            raise RuntimeError(
                "Invalid CAMERA_BACKEND. Use one of: auto, picamera2, opencv, opencv_v4l2."
            )

        if self.backend != "picamera2":
            errors.extend(self._try_start_opencv())
            if self._capture is not None:
                return

        self.stop()
        details = "; ".join(errors[-6:]) if errors else "no backend attempts succeeded"
        raise RuntimeError(
            "Camera open failed. For generic camera modules, set CAMERA_BACKEND=opencv_v4l2 and try "
            "CAMERA_INDEX=0 or 1. Ensure no other process is using the camera. "
            f"Attempts: {details}"
        )

    def _try_start_picamera2(self) -> None:
        try:
            from picamera2 import Picamera2
        except Exception:
            return

        try:
            picam2 = Picamera2()
            config = picam2.create_preview_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            picam2.configure(config)
            picam2.start()
            time.sleep(0.2)
            self._picam2 = picam2
        except Exception:
            self._picam2 = None

    def read(self):
        if self._picam2 is not None:
            frame_rgb = self._picam2.capture_array()
            return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if self._capture is None:
            raise RuntimeError("Camera has not been started.")

        ok, frame = self._capture.read()
        if not ok:
            raise RuntimeError("Failed to read frame from camera.")
        return frame

    def stop(self) -> None:
        if self._picam2 is not None:
            try:
                self._picam2.stop()
            except Exception:
                pass
            self._picam2 = None

        if self._capture is not None:
            self._capture.release()
            self._capture = None
