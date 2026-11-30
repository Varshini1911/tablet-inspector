"""Turn an EfficientAD anomaly map into defect regions and a severity label.

The same rules are mirrored in the Android app, so keep this file small and
deterministic.  Thresholds come from ``training/reports/<category>_thresholds.json``
(produced by ``calibrate.py``); the severity cut-offs come from the SOP table.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

try:  # OpenCV is optional for unit tests
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class DefectRegion:
    x: int
    y: int
    w: int
    h: int
    area_ratio: float
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _to_2d(anomaly_map: np.ndarray) -> np.ndarray:
    array = np.asarray(anomaly_map, dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D anomaly map, got shape {array.shape}")
    return array


def extract_regions(
    anomaly_map: np.ndarray,
    map_threshold: float,
    min_area_px: int = 16,
    max_regions: int = 10,
) -> list[DefectRegion]:
    """Threshold the heatmap and return bounding boxes of hot regions."""
    amap = _to_2d(anomaly_map)
    height, width = amap.shape
    mask = (amap >= float(map_threshold)).astype(np.uint8)

    if cv2 is not None:
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:  # pragma: no cover - fallback used only if OpenCV is missing
        contours = []
        visited = np.zeros_like(mask, dtype=bool)
        for y in range(height):
            for x in range(width):
                if not mask[y, x] or visited[y, x]:
                    continue
                stack, pixels = [(y, x)], []
                visited[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    pixels.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
                ys = [p[0] for p in pixels]
                xs = [p[1] for p in pixels]
                contours.append(np.array([[x, y]] for y, x in zip(ys, xs)).reshape(-1, 1, 2))

    regions: list[DefectRegion] = []
    for contour in contours:
        area = float(cv2.contourArea(contour)) if cv2 is not None else float(len(contour))
        if area < min_area_px:
            continue
        x, y, w, h = cv2.boundingRect(contour) if cv2 is not None else (
            int(contour[:, 0, 0].min()),
            int(contour[:, 0, 1].min()),
            int(contour[:, 0, 0].max() - contour[:, 0, 0].min() + 1),
            int(contour[:, 0, 1].max() - contour[:, 0, 1].min() + 1),
        )
        patch = amap[y : y + h, x : x + w]
        regions.append(
            DefectRegion(
                x=int(x),
                y=int(y),
                w=int(w),
                h=int(h),
                area_ratio=round(area / float(height * width), 6),
                score=round(float(patch.max()) if patch.size else float(amap.max()), 6),
            )
        )

    regions.sort(key=lambda r: r.area_ratio, reverse=True)
    return regions[:max_regions]


def classify_severity(
    anomaly_score: float,
    regions: list[DefectRegion],
    rules: dict,
    image_threshold: float | None = None,
) -> str:
    """Map detector output to none / minor / major / critical."""
    severity = rules["severity"]
    if float(anomaly_score) >= float(severity["critical_min_anomaly_score"]):
        return "critical"
    if not regions:
        # The image-level detector fired but localisation found no hot region.
        if image_threshold is not None and float(anomaly_score) >= float(image_threshold):
            return "minor"
        return "none"

    total_area = sum(region.area_ratio for region in regions)
    if total_area > float(severity["major_max_area_ratio"]):
        return "critical"
    if total_area > float(severity["minor_max_area_ratio"]):
        return "major"
    return "minor"


def build_summary(
    *,
    batch_id: str,
    unit_id: str,
    category: str,
    anomaly_score: float,
    regions: list[DefectRegion],
    severity: str,
    recent_defect_rate: float,
) -> dict:
    return {
        "batch_id": batch_id,
        "unit_id": unit_id,
        "product": category,
        "anomaly_score": round(float(anomaly_score), 6),
        "severity": severity,
        "defect_regions": [region.to_dict() for region in regions],
        "recent_defect_rate": round(float(recent_defect_rate), 6),
    }
