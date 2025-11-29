from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response
from app.vision import load_image, detect_boxes, draw_boxes
import io

app = FastAPI(title="Image Detection API")

@app.post("/predict")
async def predict(file: UploadFile = File(..., description="RGB image (png/jpg/jpeg)")):
    raw = await file.read()
    try:
        img = load_image(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    boxes = detect_boxes(img)
    annotated = draw_boxes(img, boxes)
    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG")
    buffer.seek(0)
    return Response(content=buffer.getvalue(), media_type="image/png")
