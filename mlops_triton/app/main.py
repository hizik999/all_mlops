from typing import List
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from utils import *
from app.triton_client import infer_ensemble


app = FastAPI(title="MLops Triton FastAPI", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer")
def infer_single(image: UploadFile = File(...)):
    """
    Один файл -> батч из 1 -> Triton -> детекции + маски.
    """
    try:
        content = image.file.read()
        tensor = load_image_to_tensor(content)
        batch = np.expand_dims(tensor, axis=0)

        outputs = infer_ensemble(batch)
        det_output0 = outputs["det_output0"]
        seg_out = outputs["seg_out"]

        det_single = det_output0[0]
        seg_single = seg_out[0]

        detections = postprocess_yolo_det(det_single)
        masks = postprocess_yolo_seg(seg_single)

        return JSONResponse(
            {
                "batch_size": 1,
                "detections": detections,
                "masks": masks,
            }
        )
    except Exception as exc:
        return JSONResponse(
            {"error": f"infer_single failed: {type(exc).__name__}: {exc}"},
            status_code=500,
        )


@app.post("/infer_batch")
def infer_batch(images: List[UploadFile] = File(...)):
    """
    Множественные файлы -> батч -> Triton -> список результатов по каждому.
    """
    if not images:
        return JSONResponse({"error": "no images provided"}, status_code=400)

    try:
        batch = build_batch_from_files(images)
        outputs = infer_ensemble(batch)

        det_output0 = outputs["det_output0"]
        seg_out = outputs["seg_out"]

        n = batch.shape[0]
        results = []

        for i in range(n):
            det_i = det_output0[i]
            seg_i = seg_out[i]

            detections = postprocess_yolo_det(det_i)
            masks = postprocess_yolo_seg(seg_i)

            results.append(
                {
                    "index": i,
                    "detections": detections,
                    "masks": masks,
                }
            )

        return JSONResponse({"batch_size": n, "results": results})
    except Exception as exc:
        return JSONResponse(
            {"error": f"infer_batch failed: {type(exc).__name__}: {exc}"},
            status_code=500,
        )
