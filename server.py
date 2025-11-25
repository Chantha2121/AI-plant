from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from PIL import Image
import io
from onnx_inference import PlantDiseaseONNXPredictor

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once
predictor = PlantDiseaseONNXPredictor(
    "mobilenetv3_large_100_plant_disease.onnx",
    "class_names_38.json"
)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    result = predictor.predict(image, top_k=3)

    return {"predictions": [
        {"label": r[0], "confidence": r[1]}
        for r in result
    ]}

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000)
