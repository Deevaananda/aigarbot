from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List

import cv2
import numpy as np

from .types import Detection


LOGGER = logging.getLogger(__name__)


class LocalHybridDetector:
    """
    Local detector tuned for Pi-class hardware.
    - Primary: TFLite SSD model (detect.tflite).
    - Secondary: OpenCV MobileNet-SSD Caffe model.
    - Fallback: contour-based can heuristic.
    """

    TARGET_CLASS_IDS = {
        39: "bottle",  # COCO 0-based
        44: "bottle",  # COCO 1-based
        41: "can",  # cup-like class in COCO 0-based
        47: "can",  # cup-like class in COCO 1-based
    }

    def __init__(self, model_path: str, conf_threshold: float) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold

        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.input_width = 0
        self.input_height = 0
        self.cv_net = None
        self.cv_prototxt = self.model_path.parent / "MobileNetSSD_deploy.prototxt"
        self.cv_caffemodel = self.model_path.parent / "MobileNetSSD_deploy.caffemodel"

        self._load_tflite_model()
        self._load_opencv_model()

    def _load_tflite_model(self) -> None:
        if not self.model_path.exists():
            LOGGER.warning("TFLite model not found at %s.", self.model_path)
            return

        interpreter_cls = None

        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore

            interpreter_cls = Interpreter
        except Exception:
            try:
                from tensorflow.lite import Interpreter  # type: ignore

                interpreter_cls = Interpreter
            except Exception:
                interpreter_cls = None

        if interpreter_cls is None:
            LOGGER.warning(
                "No TFLite interpreter found (install tflite-runtime). Using contour fallback only."
            )
            return

        self.interpreter = interpreter_cls(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        shape = self.input_details[0]["shape"]
        self.input_height = int(shape[1])
        self.input_width = int(shape[2])
        LOGGER.info("Loaded TFLite model: %s", self.model_path)

    def _load_opencv_model(self) -> None:
        if not self.cv_prototxt.exists() or not self.cv_caffemodel.exists():
            LOGGER.info(
                "OpenCV DNN model not found at %s and %s; skipping OpenCV detector.",
                self.cv_prototxt,
                self.cv_caffemodel,
            )
            return

        try:
            self.cv_net = cv2.dnn.readNetFromCaffe(str(self.cv_prototxt), str(self.cv_caffemodel))
            LOGGER.info("Loaded OpenCV DNN model: %s", self.cv_caffemodel)
        except Exception as exc:
            self.cv_net = None
            LOGGER.warning("Failed to load OpenCV DNN model: %s", exc)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        detections: List[Detection] = []

        if self.interpreter is not None:
            detections.extend(self._detect_tflite(frame))

        if self.cv_net is not None:
            detections.extend(self._detect_opencv_dnn(frame))

        detections.extend(self._detect_contour_cans(frame))

        if not detections:
            return []
        return self._nms(detections)

    def _detect_tflite(self, frame: np.ndarray) -> List[Detection]:
        assert self.interpreter is not None
        assert self.input_details is not None
        assert self.output_details is not None

        input_dtype = self.input_details[0]["dtype"]

        resized = cv2.resize(frame, (self.input_width, self.input_height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        if input_dtype == np.float32:
            tensor = (rgb.astype(np.float32) - 127.5) / 127.5
        else:
            tensor = rgb.astype(input_dtype)

        tensor = np.expand_dims(tensor, axis=0)

        self.interpreter.set_tensor(self.input_details[0]["index"], tensor)
        self.interpreter.invoke()

        boxes = np.squeeze(self.interpreter.get_tensor(self.output_details[0]["index"]))
        classes = np.squeeze(self.interpreter.get_tensor(self.output_details[1]["index"]))
        scores = np.squeeze(self.interpreter.get_tensor(self.output_details[2]["index"]))

        boxes = np.atleast_2d(boxes)
        classes = np.atleast_1d(classes)
        scores = np.atleast_1d(scores)

        h, w = frame.shape[:2]
        limit = min(len(boxes), len(classes), len(scores))

        out: List[Detection] = []
        for i in range(limit):
            conf = float(scores[i])
            if conf < self.conf_threshold:
                continue

            class_id = int(round(float(classes[i])))
            label = self.TARGET_CLASS_IDS.get(class_id) or self.TARGET_CLASS_IDS.get(class_id + 1)
            if label is None:
                continue

            y_min, x_min, y_max, x_max = boxes[i]
            x = int(max(0, x_min * w))
            y = int(max(0, y_min * h))
            bw = int(min(w - x, max(1, (x_max - x_min) * w)))
            bh = int(min(h - y, max(1, (y_max - y_min) * h)))
            if bw <= 0 or bh <= 0:
                continue

            out.append(Detection(label=label, confidence=conf, bbox=(x, y, bw, bh), source="tflite"))

        return out

    def _detect_opencv_dnn(self, frame: np.ndarray) -> List[Detection]:
        assert self.cv_net is not None

        class_names = [
            "background",
            "aeroplane",
            "bicycle",
            "bird",
            "boat",
            "bottle",
            "bus",
            "car",
            "cat",
            "chair",
            "cow",
            "diningtable",
            "dog",
            "horse",
            "motorbike",
            "person",
            "pottedplant",
            "sheep",
            "sofa",
            "train",
            "tvmonitor",
        ]

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, scalefactor=0.007843, size=(300, 300), mean=127.5)
        self.cv_net.setInput(blob)
        preds = self.cv_net.forward()

        out: List[Detection] = []
        for i in range(preds.shape[2]):
            conf = float(preds[0, 0, i, 2])
            if conf < self.conf_threshold:
                continue

            class_id = int(preds[0, 0, i, 1])
            if class_id < 0 or class_id >= len(class_names):
                continue

            label = class_names[class_id]
            if label != "bottle":
                continue

            x1 = int(preds[0, 0, i, 3] * w)
            y1 = int(preds[0, 0, i, 4] * h)
            x2 = int(preds[0, 0, i, 5] * w)
            y2 = int(preds[0, 0, i, 6] * h)

            x = max(0, min(x1, w - 1))
            y = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            bw = max(1, x2 - x)
            bh = max(1, y2 - y)

            out.append(Detection(label="bottle", confidence=conf, bbox=(x, y, bw, bh), source="opencv"))

        return out

    def _detect_contour_cans(self, frame: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 60, 160)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = frame.shape[0] * frame.shape[1]
        out: List[Detection] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 250 or area > 0.35 * frame_area:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue

            circularity = 4.0 * math.pi * area / (perimeter * perimeter)
            x, y, bw, bh = cv2.boundingRect(contour)
            aspect = bw / float(max(bh, 1))

            if circularity < 0.58 or circularity > 1.35:
                continue
            if aspect < 0.45 or aspect > 1.45:
                continue

            conf = min(0.55, 0.24 + circularity * 0.35)
            if conf < max(0.18, self.conf_threshold - 0.12):
                continue

            out.append(Detection(label="can", confidence=float(conf), bbox=(x, y, bw, bh), source="contour"))

        return out

    def _nms(self, detections: List[Detection]) -> List[Detection]:
        boxes = [list(det.bbox) for det in detections]
        scores = [float(det.confidence) for det in detections]

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            score_threshold=max(0.18, self.conf_threshold - 0.1),
            nms_threshold=0.4,
        )

        if indices is None or len(indices) == 0:
            return detections

        idx = np.array(indices).reshape(-1)
        return [detections[int(i)] for i in idx]


def estimate_distance_m(detection: Detection, focal_length_px: float) -> float:
    """
    Approximate pinhole-camera distance from bbox height.
    Calibrate focal_length_px and object heights on your robot for best accuracy.
    """
    object_height_m = 0.23 if detection.label == "bottle" else 0.12
    pixel_height = max(1, detection.bbox[3])
    return (object_height_m * focal_length_px) / pixel_height
