from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: BBox
    source: str = "local"


@dataclass
class CloudVerification:
    available: bool
    is_garbage: bool
    category: str
    confidence: float
    reason: str = ""
