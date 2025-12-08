#!/usr/bin/env python3
import argparse
import json
import os
from typing import Any, Dict, List, Tuple
from utils import SEG_CLASS_NAMES, DET_CLASS_NAMES
import requests
from PIL import Image, ImageDraw, ImageFont


TRITON_API_URL = "http://localhost:8080/infer_batch"
DEFAULT_SCORE_THRESHOLD = 0.5


def get_det_label(class_id: int, score: float) -> str:
    """Текст подписи для детекции (красные боксы)."""
    if 0 <= class_id < len(DET_CLASS_NAMES):
        name = DET_CLASS_NAMES[class_id]
    else:
        name = f"id{class_id}"
    return f"{name} {score:.2f}"


def get_seg_label(class_id: int, score: float) -> str:
    """Текст подписи для сегментации (зелёные боксы)."""
    if 0 <= class_id < len(SEG_CLASS_NAMES):
        name = SEG_CLASS_NAMES[class_id]
    else:
        name = f"class_{class_id}"
    return f"{name} {score:.2f}"


def draw_detections(
    img: Image.Image,
    detections: List[Dict[str, Any]],
    masks: List[Dict[str, Any]] | None,
    score_thr: float,
) -> Image.Image:
    """
    Рисует:
      - зелёные боксы по сегментации (masks), с подписями class_name/score
      - красные боксы по детекциям (detections), с подписями class_id/score
    """
    img = img.convert("RGB")
    w_img, h_img = img.size

    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    # сегментация зеленые
    if masks:
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        mdraw = ImageDraw.Draw(overlay)

        for m in masks:
            bbox = m.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = map(float, bbox)

            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))

            x1 = max(0.0, min(x1, w_img - 1))
            y1 = max(0.0, min(y1, h_img - 1))
            x2 = max(0.0, min(x2, w_img - 1))
            y2 = max(0.0, min(y2, h_img - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            class_id = int(m.get("class_id", -1))
            score = float(m.get("score", 0.0))
            label = get_seg_label(class_id, score)

            mdraw.rectangle(
                [x1, y1, x2, y2],
                outline=(0, 255, 0, 255),
                width=2,
                fill=(0, 255, 0, 40),
            )

            # подпись над рамкой
            text_x = x1
            text_y = max(0, y1 - 16)
            mdraw.text((text_x, text_y), label, fill=(0, 255, 0, 255), font=font)

        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(img)

    # детекция красные 
    for d in detections:
        score = float(d.get("score", 0.0))
        if score < score_thr:
            continue

        x1 = float(d["x1"])
        y1 = float(d["y1"])
        x2 = float(d["x2"])
        y2 = float(d["y2"])

        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        x1 = max(0.0, min(x1, w_img - 1))
        y1 = max(0.0, min(y1, h_img - 1))
        x2 = max(0.0, min(x2, w_img - 1))
        y2 = max(0.0, min(y2, h_img - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(d.get("class_id", -1))
        label = get_det_label(class_id, score)

        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)

        if hasattr(draw, "textbbox"):
            bbox_text = draw.textbbox((x1, y1), label, font=font)
            text_w = bbox_text[2] - bbox_text[0]
            text_h = bbox_text[3] - bbox_text[1]
        else:
            text_w, text_h = font.getsize(label)

        tx1 = x1
        ty1 = max(0, y1 - text_h)
        tx2 = tx1 + text_w
        ty2 = ty1 + text_h

        draw.rectangle([tx1, ty1, tx2, ty2], fill="red")
        draw.text((tx1, ty1), label, font=font, fill="white")

    return img


def infer_images(image_paths: List[str]) -> Dict[str, Any]:
    """
    Отправляет список картинок на FastAPI /infer_batch.
    Возвращает распарсенный JSON.
    """
    files: List[Tuple[str, Tuple[str, Any, str]]] = []
    opened_files: List[Any] = []

    try:
        for path in image_paths:
            f = open(path, "rb")
            opened_files.append(f)
            files.append(("images", (os.path.basename(path), f, "image/jpeg")))

        resp = requests.post(TRITON_API_URL, files=files, timeout=120)
        resp.raise_for_status()
        return resp.json()
    finally:
        for f in opened_files:
            try:
                f.close()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Визуализация результата YOLO через FastAPI /infer_batch"
    )
    parser.add_argument("--image", required=True, help="входное изображение")
    parser.add_argument("--output", required=True, help="куда сохранить результат")
    parser.add_argument(
        "--score-thr",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD,
        help=f"порог score для отображения (по умолчанию {DEFAULT_SCORE_THRESHOLD})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.image):
        raise FileNotFoundError(args.image)

    print(f"- Отправляю {args.image} на {TRITON_API_URL} ...")
    data = infer_images([args.image])

    results = data.get("results", [])
    if not results:
        raise RuntimeError(
            f"Пустой ответ сервера: {json.dumps(data, indent=2, ensure_ascii=False)}"
        )

    first = results[0]
    detections: List[Dict[str, Any]] = first.get("detections", [])
    masks: List[Dict[str, Any]] = first.get("masks", [])

    print(f"- Сырых детекций: {len(detections)}, масок: {len(masks)}")
    print(f"- Визуализируем с порогом score >= {args.score_thr}")

    img = Image.open(args.image)
    img = draw_detections(img, detections, masks, score_thr=args.score_thr)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    img.save(args.output)
    print(f"- Готово: {args.output}")


if __name__ == "__main__":
    main()
