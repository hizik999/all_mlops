import os
from functools import lru_cache

import numpy as np
from tritonclient.http import InferenceServerClient, InferInput, InferRequestedOutput


TRITON_URL = os.environ.get("TRITON_URL", "triton:8000")
ENSEMBLE_MODEL_NAME = os.environ.get("TRITON_ENSEMBLE_MODEL", "yolo_ensemble")


@lru_cache(maxsize=1)
def get_triton_client() -> InferenceServerClient:
    return InferenceServerClient(url=TRITON_URL, verbose=False)


def infer_ensemble(batch: np.ndarray) -> dict:
    """
    Отправляет батч [N, 3, H, W] в модель yolo_ensemble и возвращает сырые выходы как numpy-массивы.

    Возвращает словарь:
    {
        "det_output0": np.ndarray [N, 84, anchors],
        "seg_out":     np.ndarray [N, 21, H, W],
    }
    """
    client = get_triton_client()

    if batch.dtype != np.float32:
        batch = batch.astype(np.float32)

    infer_input = InferInput("IMAGE", batch.shape, "FP32")
    infer_input.set_data_from_numpy(batch)

    outputs = [
        InferRequestedOutput("det_output0"),
        InferRequestedOutput("seg_out"),
    ]

    response = client.infer(
        model_name=ENSEMBLE_MODEL_NAME,
        inputs=[infer_input],
        outputs=outputs,
    )

    det_output0 = response.as_numpy("det_output0")
    seg_out = response.as_numpy("seg_out")

    return {
        "det_output0": det_output0,
        "seg_out": seg_out,
    }
