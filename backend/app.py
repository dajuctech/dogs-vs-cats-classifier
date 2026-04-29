import io
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf

app = FastAPI(title="Dogs vs Cats Classifier")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = ["Cat", "Dog"]
IMG_SIZE = (300, 300)

model = None


def load_model():
    global model
    if model is None:
        try:
            try:
                model = tf.keras.models.load_model("model/dogs_vs_cats_transfer.keras")
            except Exception:
                model = tf.keras.models.load_model("model/dogs_vs_cats_transfer.h5")
        except Exception as e:
            raise RuntimeError(f"Could not load model: {e}")


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype="float32") / 255.0
    arr = arr.reshape(1, *IMG_SIZE, 3)
    return arr


@app.on_event("startup")
async def startup():
    load_model()


@app.get("/")
def root():
    return {"status": "Dogs vs Cats API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    image_bytes = await file.read()

    try:
        arr = preprocess(image_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image.")

    prob = float(model.predict(arr, verbose=0)[0][0])
    predicted_index = 1 if prob > 0.5 else 0
    confidence = prob if prob > 0.5 else (1 - prob)

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(confidence * 100, 2),
        "all_probabilities": {
            "Cat": round((1 - prob) * 100, 2),
            "Dog": round(prob * 100, 2),
        },
    }
