from typing import List, Tuple
import io
import numpy as np
from PIL import Image, ImageDraw
import cv2

def load_image(file_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(file_bytes)).convert("RGB")

def detect_boxes(img: Image.Image) -> List[Tuple[int, int, int, int]]:
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h > 100:
            boxes.append((x, y, w, h))
    return boxes

def draw_boxes(img: Image.Image, boxes: List[Tuple[int, int, int, int]]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    for (x, y, w, h) in boxes:
        draw.rectangle([(x, y), (x + w, y + h)], outline=(255, 0, 0), width=3)
    return out
