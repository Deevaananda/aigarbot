from __future__ import annotations

from pathlib import Path
import io
import zipfile

import requests


MODEL_URL = "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
MODEL_MEMBER = "detect.tflite"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    out_path = model_dir / "detect.tflite"
    print(f"Downloading model from: {MODEL_URL}")
    response = requests.get(MODEL_URL, timeout=45)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content), "r") as archive:
        candidates = [name for name in archive.namelist() if name.endswith(MODEL_MEMBER)]
        if not candidates:
            raise RuntimeError("Model file detect.tflite was not found in downloaded archive.")

        with archive.open(candidates[0], "r") as src, out_path.open("wb") as dst:
            dst.write(src.read())

    print(f"Saved model to: {out_path}")


if __name__ == "__main__":
    main()
