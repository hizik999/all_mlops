from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class SegmentationMask:
    mask: np.ndarray
    score: float
    label: int
    box: Tuple[float, float, float, float]


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def postprocess_yolo_seg(
    masks: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    boxes: np.ndarray,
    mask_threshold: float = 0.5,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> List[SegmentationMask]:
    keep = scores >= score_threshold
    masks = masks[keep]
    scores = scores[keep]
    labels = labels[keep]
    boxes = boxes[keep]

    if masks.size == 0:
        return []

    masks_bin = masks >= mask_threshold

    order = scores.argsort()[::-1]
    result: List[SegmentationMask] = []

    for idx in order:
        m = masks_bin[idx]
        s = float(scores[idx])
        l = int(labels[idx])
        b = boxes[idx]

        should_keep = True
        for existing in result:
            if existing.label == l:
                if _mask_iou(existing.mask, m) > iou_threshold:
                    should_keep = False
                    break

        if should_keep:
            result.append(
                SegmentationMask(
                    mask=m,
                    score=s,
                    label=l,
                    box=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                )
            )

    return result
