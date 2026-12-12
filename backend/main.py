from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO
import base64
import logging
import cv2
import numpy as np
from backend.services.prediction_service import get_predictor
from backend.services.gradcam import generate_gradcam

app = FastAPI(
    title="PlantGuard AI API",
    description="Plant disease classification using ResNet50 and Grad-CAM",
    version="1.0.0"
)

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

@app.get("/")
def home():
    return {
        "message": "Welcome to PlantGuard AI API"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "ResNet50"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read(MAX_IMAGE_SIZE + 1)
    await file.close()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(contents) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    try:
        with Image.open(BytesIO(contents)) as check_image:
            image_format = check_image.format
            check_image.verify()

        if image_format not in ["JPEG", "PNG"]:
            raise HTTPException(
                status_code=400,
                detail="Only JPG, JPEG, and PNG images are supported."
            )

        image = Image.open(BytesIO(contents)).convert("RGB")

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file."
        )

    try:
        predictor = get_predictor()
        result = generate_gradcam(predictor, image)

        predicted_idx = result["predicted_idx"]
        confidence = result["confidence"]

        idx_to_class = predictor.idx_to_class

        if isinstance(idx_to_class, dict):
            predicted_class = idx_to_class.get(
                predicted_idx,
                idx_to_class.get(str(predicted_idx))
            )
        else:
            predicted_class = idx_to_class[predicted_idx]

        if predicted_class is None:
            raise ValueError("Predicted class mapping not found.")

        status = (
            "Healthy"
            if predicted_class.endswith("_healthy")
            else "Diseased"
        )

        heatmap_array = np.array(
            result["heatmap"].convert("L")
        )

        colored_heatmap = cv2.applyColorMap(
            heatmap_array,
            cv2.COLORMAP_JET
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB
        )

        colored_heatmap = Image.fromarray(colored_heatmap)

        overlay = Image.blend(
            result["input_image"].convert("RGB"),
            colored_heatmap,
            alpha=0.35
        )

        image_buffer = BytesIO()
        overlay.save(image_buffer, format="PNG")

        encoded_image = base64.b64encode(
            image_buffer.getvalue()
        ).decode("utf-8")

        gradcam_data_uri = (
            f"data:image/png;base64,{encoded_image}"
        )

        return { # respon API
            "predicted_class": predicted_class,
            "confidence": float(confidence),
            "status": status,
            "gradcam_available": True,
            "gradcam_image": gradcam_data_uri
        }

    except Exception:
        logging.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the prediction."
        )