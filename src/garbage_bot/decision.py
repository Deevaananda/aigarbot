from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .types import CloudVerification, Detection


@dataclass
class FusionDecision:
    should_track: bool
    should_pick: bool
    score: float
    reason: str


def fuse_decision(
    detection: Detection,
    cloud: CloudVerification,
    distance_m: float,
    settings: Settings,
) -> FusionDecision:
    if distance_m > settings.max_engage_distance_m:
        return FusionDecision(False, False, 0.0, "target too far")

    local_score = detection.confidence if detection.label in {"bottle", "can"} else 0.2 * detection.confidence

    cloud_score = 0.0
    if cloud.available:
        if cloud.is_garbage and cloud.category in {"bottle", "can", "other"}:
            cloud_score = cloud.confidence
        elif not cloud.is_garbage:
            cloud_score = -0.6 * cloud.confidence
    elif detection.confidence >= 0.80:
        cloud_score = 0.1

    score = 0.6 * local_score + 0.4 * max(0.0, cloud_score)
    score = max(0.0, min(1.0, score))

    if cloud.available and (not cloud.is_garbage) and cloud.confidence >= 0.70:
        score *= 0.5

    should_track = score >= settings.fusion_track_threshold
    should_pick = (
        should_track
        and score >= settings.fusion_pick_threshold
        and distance_m <= settings.pickup_distance_m
    )

    reason = (
        f"local={local_score:.2f}, cloud={cloud_score:.2f}, "
        f"distance={distance_m:.2f}m, final={score:.2f}"
    )
    return FusionDecision(should_track, should_pick, score, reason)
