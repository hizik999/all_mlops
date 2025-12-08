from typing import List, Dict, Any
import io
import numpy as np
from fastapi import UploadFile
from PIL import Image


IMG_SIZE = 640
DET_SCORE_THR = 0.6
DET_IOU_THR = 0.5
DET_MAX_DETS = 100
SEG_SCORE_THR = 0.5
SEG_MIN_AREA = 50
SEG_CLASS_NAMES = [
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
DET_CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorbike",
    "aeroplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "sofa",
    "pottedplant",
    "bed",
    "diningtable",
    "toilet",
    "tvmonitor",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def load_image_to_tensor(file_bytes: bytes) -> np.ndarray:
    """
    bytes -> [3, H, W] float32 в [0,1], H=W=IMG_SIZE
    """
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(image).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return arr


def build_batch_from_files(files: List[UploadFile]) -> np.ndarray:
    """
    Список UploadFile -> батч [N, 3, H, W]
    """
    tensors = []
    for f in files:
        content = f.file.read()
        tensors.append(load_image_to_tensor(content))
    return np.stack(tensors, axis=0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _bbox_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """
    IoU одного бокса с массивом боксов.
    Формат: [x1, y1, x2, y2]
    """
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    union = area_box + area_boxes - inter + 1e-6
    return inter / union


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float,
    max_dets: int,
) -> List[int]:
    """
    Возвращает индексы оставшихся боксов.
    """
    if boxes.size == 0:
        return []

    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0 and len(keep) < max_dets:
        i = int(order[0])
        keep.append(i)

        if order.size == 1:
            break

        ious = _bbox_iou(boxes[i], boxes[order[1:]])
        inds = np.where(ious <= iou_thresh)[0]
        order = order[inds + 1]

    return keep


def postprocess_yolo_det(
    det_output0_single: np.ndarray,
    score_thresh: float = DET_SCORE_THR,
    iou_thresh: float = DET_IOU_THR,
    max_dets: int = DET_MAX_DETS,
) -> List[Dict[str, Any]]:
    """
    Постобработка выхода детекции для одного изображения.

    det_output0_single: [84, 8400]
      84 = 4 координаты + 80 логитов классов.
    Возвращает список детекций.
    """
    if det_output0_single.shape[0] != 84:
        raise ValueError(
            f"Unexpected det_output0 shape[0]: {det_output0_single.shape[0]}, expected 84"
        )

    anchors = det_output0_single.T
    boxes = anchors[:, :4]
    class_logits = anchors[:, 4:]

    class_scores = _sigmoid(class_logits)
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

    # фильтр по порогу
    keep_mask = scores >= score_thresh
    if not np.any(keep_mask):
        return []

    boxes = boxes[keep_mask]
    scores = scores[keep_mask]
    class_ids = class_ids[keep_mask]

    # NMS
    keep_idx = nms_boxes(boxes, scores, iou_thresh=iou_thresh, max_dets=max_dets)
    boxes = boxes[keep_idx]
    scores = scores[keep_idx]
    class_ids = class_ids[keep_idx]

    detections: List[Dict[str, Any]] = []
    for b, s, c in zip(boxes, scores, class_ids):
        detections.append(
            {
                "x1": float(b[0]),
                "y1": float(b[1]),
                "x2": float(b[2]),
                "y2": float(b[3]),
                "score": float(s),
                "class_id": int(c),
            }
        )
    return detections


def softmax_channel(x: np.ndarray) -> np.ndarray:
    """
    Softmax по оси 0 (канал), x: [C, H, W]
    """
    x_max = np.max(x, axis=0, keepdims=True)
    e_x = np.exp(x - x_max)
    sum_e = np.sum(e_x, axis=0, keepdims=True) + 1e-9
    return e_x / sum_e


def postprocess_yolo_seg(
    seg_out_single: np.ndarray,
    score_thresh: float = 0.5,
    min_area: int = 50,
) -> List[Dict[str, Any]]:
    """
    Простая постобработка сегментации для одного изображения.

    seg_out_single: [C, H, W] = [21, 640, 640]
    Возвращает список масок как bbox'ы + класс + score:
    [
      {
        "class_id": int,
        "class_name": str,
        "score": float,
        "bbox": [x1, y1, x2, y2]
      }, ...
    ]
    """

    if seg_out_single.ndim != 3:
        raise ValueError(
            f"Unexpected seg_out_single ndim: {seg_out_single.ndim}, expected 3"
        )

    num_classes, height, width = seg_out_single.shape

    probs = softmax_channel(seg_out_single)
    class_map = np.argmax(probs, axis=0)
    score_map = np.max(probs, axis=0)

    masks_info: List[Dict[str, Any]] = []

    # класс 0 считаем фоном
    for c in range(1, num_classes):
        mask = (class_map == c) & (score_map >= score_thresh)
        if not np.any(mask):
            continue

        ys, xs = np.where(mask)
        if ys.size < min_area:
            continue

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        mean_score = float(score_map[mask].mean())

        if 0 <= c < len(SEG_CLASS_NAMES):
            class_name = SEG_CLASS_NAMES[c]
        else:
            class_name = f"class_{c}"

        masks_info.append(
            {
                "class_id": int(c),
                "class_name": class_name,
                "score": mean_score,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            }
        )

    return masks_info
