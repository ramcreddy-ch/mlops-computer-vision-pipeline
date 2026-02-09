"""
Image Classification Serving API

FastAPI server for image classification inference.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
import numpy as np
import io
import logging

from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Image Classification API",
    description="CV model inference service",
    version="1.0.0",
)

# Simulated class labels
CLASSES = [
    "cat", "dog", "bird", "car", "plane",
    "ship", "truck", "horse", "deer", "frog"
]


class PredictionResponse(BaseModel):
    """Classification response."""
    class_name: str
    confidence: float
    all_predictions: dict
    inference_time_ms: float


@app.get("/")
async def root():
    return {
        "name": "Image Classification API",
        "version": "1.0.0",
        "classes": CLASSES,
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Classify uploaded image.
    
    Args:
        file: Image file
    
    Returns:
        Class predictions with confidence
    """
    import time
    start = time.time()
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Resize for processing
        image = image.resize((224, 224))
        
        # Simulate inference
        np.random.seed(hash(contents) % 2**32)
        probabilities = np.random.dirichlet(np.ones(len(CLASSES)))
        
        # Get top prediction
        top_idx = np.argmax(probabilities)
        class_name = CLASSES[top_idx]
        confidence = float(probabilities[top_idx])
        
        inference_time = (time.time() - start) * 1000
        
        return PredictionResponse(
            class_name=class_name,
            confidence=round(confidence, 4),
            all_predictions={
                CLASSES[i]: round(float(probabilities[i]), 4)
                for i in range(len(CLASSES))
            },
            inference_time_ms=round(inference_time, 2),
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch_predict")
async def batch_predict(files: list[UploadFile] = File(...)):
    """Classify multiple images."""
    results = []
    for file in files:
        result = await predict(file)
        results.append({"filename": file.filename, **result.dict()})
    return {"predictions": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
