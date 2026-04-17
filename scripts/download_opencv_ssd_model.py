from __future__ import annotations

from pathlib import Path

import requests


PROTO_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MODEL_URL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"


def _download(url: str, out_path: Path) -> None:
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    out_path.write_bytes(response.content)
    print(f"Saved: {out_path}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    proto_path = model_dir / "MobileNetSSD_deploy.prototxt"
    model_path = model_dir / "MobileNetSSD_deploy.caffemodel"

    print("Downloading OpenCV SSD prototxt...")
    _download(PROTO_URL, proto_path)
    print("Downloading OpenCV SSD caffemodel...")
    _download(MODEL_URL, model_path)
    print("OpenCV SSD model download complete.")


if __name__ == "__main__":
    main()
