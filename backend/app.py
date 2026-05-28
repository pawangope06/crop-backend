from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, UploadFile
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import json
import io

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# LOAD MODEL
# =====================================================

model = load_model("model_mobilenet_final.keras")

# =====================================================
# LOAD CLASS NAMES
# =====================================================

with open("class_names.json", "r") as f:
    class_names = json.load(f)

print("Loaded Classes:", len(class_names))

IMG_SIZE = (224, 224)

# =====================================================
# HOME ROUTE
# =====================================================

@app.get("/")
def home():
    return {"message": "Crop Disease Detection API Running"}

# =====================================================
# PREDICTION ROUTE
# =====================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = image.resize(IMG_SIZE)

    img_array = img_to_array(image)

    img_array = img_array / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_index = int(np.argmax(prediction))

    confidence = float(np.max(prediction))

    predicted_class = class_names[predicted_index]

    return {
        "prediction": predicted_class,
        "confidence": round(confidence * 100, 2)
    }