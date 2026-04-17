from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, List

import cv2
import requests

from .config import Settings
from .types import CloudVerification, Detection


JSON_PROMPT = (
    "Classify the object in this image crop for a road-cleaning robot. "
    "Return JSON only with keys: is_garbage (bool), category (bottle|can|other|none), "
    "confidence (0..1), reason (short string)."
)

DETECT_PROMPT = (
    "Detect visible roadside trash objects in this full frame. "
    "Return JSON only with key detections, where detections is a list of objects with keys: "
    "label (bottle|can|other), confidence (0..1), "
    "bbox_norm ([x_min,y_min,x_max,y_max] normalized to 0..1). "
    "Only include likely garbage objects and do not include people/vehicles/background."
)


class CloudVerifier:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def verify(self, frame, detection: Detection) -> CloudVerification:
        if not self.settings.use_cloud:
            return CloudVerification(False, False, "none", 0.0, "cloud disabled")

        crop = self._crop(frame, detection)
        if crop is None:
            return CloudVerification(False, False, "none", 0.0, "invalid crop")

        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return CloudVerification(False, False, "none", 0.0, "jpeg encoding failed")

        image_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        prompt = (
            f"Local detector guess: {detection.label} (conf={detection.confidence:.2f}). "
            f"{JSON_PROMPT}"
        )

        try:
            if self.settings.cloud_provider == "openai":
                text = self._call_openai(prompt, image_b64)
            else:
                text = self._call_gemini(prompt, image_b64)

            parsed = self._parse_json(text)
            return CloudVerification(
                available=True,
                is_garbage=bool(parsed["is_garbage"]),
                category=str(parsed["category"]),
                confidence=float(parsed["confidence"]),
                reason=str(parsed.get("reason", "")),
            )
        except Exception as exc:
            return CloudVerification(False, False, "none", 0.0, f"cloud error: {exc}")

    def detect(self, frame) -> List[Detection]:
        if not self.settings.use_cloud:
            return []

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return []

        image_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        try:
            if self.settings.cloud_provider == "openai":
                text = self._call_openai(DETECT_PROMPT, image_b64)
            else:
                text = self._call_gemini(DETECT_PROMPT, image_b64)
            return self._parse_detection_list(text, frame.shape[1], frame.shape[0])
        except Exception:
            return []

    def _crop(self, frame, detection: Detection):
        x, y, w, h = detection.bbox
        pad_x = int(w * 0.35)
        pad_y = int(h * 0.35)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame.shape[1], x + w + pad_x)
        y2 = min(frame.shape[0], y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    def _call_gemini(self, prompt: str, image_b64: str) -> str:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is empty")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent?key={self.settings.gemini_api_key}"
        )
        payload: Dict[str, Any] = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0},
        }

        response = requests.post(url, json=payload, timeout=15)
        response.raise_for_status()
        body = response.json()

        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned no candidates")

        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        text = "\n".join(t for t in texts if t).strip()
        if not text:
            raise RuntimeError("Gemini response contained no text")
        return text

    def _call_openai(self, prompt: str, image_b64: str) -> str:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is empty")

        url = "https://api.openai.com/v1/responses"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.settings.openai_model,
            "temperature": 0,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{image_b64}",
                        },
                    ],
                }
            ],
        }

        response = requests.post(url, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        body = response.json()

        output_text = body.get("output_text")
        if output_text:
            return str(output_text)

        chunks = []
        for out in body.get("output", []):
            for item in out.get("content", []):
                text = item.get("text")
                if text:
                    chunks.append(str(text))

        text = "\n".join(chunks).strip()
        if not text:
            raise RuntimeError("OpenAI response contained no text")
        return text

    def _parse_json(self, text: str) -> Dict[str, Any]:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise RuntimeError("No JSON object in model response")

        data = json.loads(match.group(0))

        category = str(data.get("category", "none")).strip().lower()
        if category not in {"bottle", "can", "other", "none"}:
            category = "other"

        confidence = float(data.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))

        return {
            "is_garbage": bool(data.get("is_garbage", False)),
            "category": category,
            "confidence": confidence,
            "reason": str(data.get("reason", "")),
        }

    def _parse_detection_list(self, text: str, frame_w: int, frame_h: int) -> List[Detection]:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return []

        data = json.loads(match.group(0))
        raw = data.get("detections", [])
        if not isinstance(raw, list):
            return []

        out: List[Detection] = []
        for item in raw:
            if not isinstance(item, dict):
                continue

            label = str(item.get("label", "other")).strip().lower()
            if label not in {"bottle", "can", "other"}:
                label = "other"

            try:
                confidence = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                continue
            confidence = max(0.0, min(1.0, confidence))

            bbox_norm = item.get("bbox_norm")
            if not isinstance(bbox_norm, list) or len(bbox_norm) != 4:
                continue

            try:
                x_min = max(0.0, min(1.0, float(bbox_norm[0])))
                y_min = max(0.0, min(1.0, float(bbox_norm[1])))
                x_max = max(0.0, min(1.0, float(bbox_norm[2])))
                y_max = max(0.0, min(1.0, float(bbox_norm[3])))
            except (TypeError, ValueError):
                continue

            if x_max <= x_min or y_max <= y_min:
                continue

            x = int(x_min * frame_w)
            y = int(y_min * frame_h)
            w = int((x_max - x_min) * frame_w)
            h = int((y_max - y_min) * frame_h)
            w = max(1, min(frame_w - x, w))
            h = max(1, min(frame_h - y, h))
            x = max(0, min(frame_w - 1, x))
            y = max(0, min(frame_h - 1, y))

            out.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    bbox=(x, y, w, h),
                    source="cloud",
                )
            )

        return out
