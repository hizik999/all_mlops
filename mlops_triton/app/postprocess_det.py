from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np


@dataclass
class Detection:
    box: Tuple[float, float, float, float]
    score: float
    label: int


def _iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    if boxes.size == 0:
        return []

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        rest = order[1:]
        ious = np.array([_iou(boxes[i], boxes[j]) for j in rest], dtype=np.float32)
        idxs = np.where(ious <= iou_threshold)[0]
        order = rest[idxs]

    return keep


def postprocess_yolo_det(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    orig_image_shape: Optional[Tuple[int, int]] = None,
    input_size: Tuple[int, int] = (640, 640),
) -> List[Detection]:
    mask = scores >= score_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    labels = labels[mask]

    if boxes.size == 0:
        return []

    keep = nms(boxes, scores, iou_threshold)

    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    if orig_image_shape is not None:
        h, w = orig_image_shape
        in_h, in_w = input_size[1], input_size[0]
        scale_x = w / in_w
        scale_y = h / in_h

        boxes[:, 0] *= scale_x
        boxes[:, 2] *= scale_x
        boxes[:, 1] *= scale_y
        boxes[:, 3] *= scale_y

    result = [
        Detection(
            box=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            score=float(s),
            label=int(l),
        )
        for b, s, l in zip(boxes, scores, labels)
    ]
    return result
