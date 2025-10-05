from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .schemas import BoundingBox, Detection, ModelPrediction


def iou(a: BoundingBox, b: BoundingBox) -> float:
    xA = max(a.xmin, b.xmin)
    yA = max(a.ymin, b.ymin)
    xB = min(a.xmax, b.xmax)
    yB = min(a.ymax, b.ymax)
    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (a.xmax - a.xmin)) * max(0.0, (a.ymax - a.ymin))
    area_b = max(0.0, (b.xmax - b.xmin)) * max(0.0, (b.ymax - b.ymin))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _BoxWithWeight:
    bbox: BoundingBox
    weight: float


def _weighted_average(boxes: Sequence[_BoxWithWeight]) -> BoundingBox:
    total = sum(b.weight for b in boxes)
    if total <= 0:
        # Fallback: simple average
        total = float(len(boxes))
        weights = [1.0 for _ in boxes]
    else:
        weights = [b.weight for b in boxes]
    xs = [b.bbox.xmin for b in boxes]
    ys = [b.bbox.ymin for b in boxes]
    xe = [b.bbox.xmax for b in boxes]
    ye = [b.bbox.ymax for b in boxes]
    return BoundingBox(
        xmin=sum(w * x for w, x in zip(weights, xs)) / total,
        ymin=sum(w * y for w, y in zip(weights, ys)) / total,
        xmax=sum(w * x for w, x in zip(weights, xe)) / total,
        ymax=sum(w * y for w, y in zip(weights, ye)) / total,
    )


def fuse_consensus_box(
    predictions: Sequence[ModelPrediction],
    final_class_id: int,
    iou_threshold: float = 0.5,
) -> Optional[Tuple[BoundingBox, float]]:
    """Weighted Box Fusion on boxes supporting the winning class.

    - Select one box per model: its top_detection if it matches final_class_id.
    - Cluster boxes by IoU (> threshold).
    - Choose the cluster with highest total weight (confidence sum).
    - Fuse by confidence-weighted average of coordinates.

    Returns (fused_bbox, total_confidence) or None if no supporting boxes.
    """
    candidates: List[_BoxWithWeight] = []
    for pred in predictions:
        top = pred.top_detection
        if top is None or top.class_id != final_class_id:
            continue
        candidates.append(_BoxWithWeight(bbox=top.bbox, weight=top.confidence))

    if not candidates:
        return None

    # With <= 1 box, nothing to fuse
    if len(candidates) == 1:
        bw = candidates[0]
        return bw.bbox, bw.weight

    # Greedy clustering by IoU
    clusters: List[List[_BoxWithWeight]] = []
    for bw in sorted(candidates, key=lambda x: x.weight, reverse=True):
        placed = False
        for cluster in clusters:
            # Compare with fused representative of this cluster
            rep = _weighted_average(cluster)
            if iou(rep, bw.bbox) >= iou_threshold:
                cluster.append(bw)
                placed = True
                break
        if not placed:
            clusters.append([bw])

    # Pick cluster with highest total weight
    best_cluster = max(clusters, key=lambda c: sum(b.weight for b in c))
    fused = _weighted_average(best_cluster)
    total_conf = sum(b.weight for b in best_cluster)
    return fused, total_conf

