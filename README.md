# Dogs vs Cats Classifier

An end-to-end web application that classifies images as either a cat or a dog using MobileNetV2 transfer learning.

**Stack:** FastAPI · Streamlit · TensorFlow/Keras · uv  
**Dataset:** Dogs vs Cats — vvsmall (6,000 train / 1,800 val)  
**Approach:** MobileNetV2 pretrained on ImageNet (frozen) + custom classification head  
**Final accuracy:** ~94% validation accuracy

---

## The Problem This Solves

The skeleton baseline CNN achieved 99.98% training accuracy but only 66.78% validation accuracy — a textbook case of overfitting. With just 6,000 training images, the model memorised every photo instead of learning to generalise.

Transfer learning with MobileNetV2 closes that gap from 33 percentage points down to ~3, reaching 94% validation accuracy by reusing features already learned from 1.2 million ImageNet images.

| Model | Train Accuracy | Val Accuracy |
|---|---|---|
| Baseline CNN (skeleton) | 99.98% | 66.78% |
| MobileNetV2 Transfer Learning | ~97% | ~94% |

---

## Project Structure

```
dogs-vs-cats-app/
├── backend/
│   └── app.py                          # FastAPI prediction API
├── frontend/
│   └── streamlit_app.py                # Streamlit upload UI
├── model/
│   └── dogs_vs_cats_transfer.keras     # Trained model — generate via notebook
├── test_images/                        # Sample cat and dog images for testing
├── dogs_vs_cats_training.ipynb         # Training notebook — run this first
├── dogs-vs-cats-vvsmall.zip            # Dataset zip
├── pyproject.toml                      # uv dependency manifest
└── README.md
```

---

## Model Architecture

```
Input (224×224×3 RGB)
    ↓
Data Augmentation (rotation ±20°, zoom 20%, horizontal flip)
    ↓
MobileNetV2 — pretrained on ImageNet, FROZEN (154 layers, 0 weight updates)
    ↓
Flatten → 62,720 values
    ↓
Dense(512, ReLU) + L2 regularisation
    ↓
BatchNormalization
    ↓
Dropout(0.3)
    ↓
Dense(1, sigmoid) → P(dog) ∈ [0, 1]
```

- Above 0.5 → Dog
- Below 0.5 → Cat

**Training settings:**
- Optimiser: Adam (lr=0.001)
- Loss: Binary crossentropy
- Epochs: up to 20 with EarlyStopping
- Batch size: 32

---

## Setup

### Prerequisites

- Python 3.11 or higher
- [uv](https://docs.astral.sh/uv/) package manager

### 1 — Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2 — Install dependencies

```bash
cd dogs-vs-cats-app
uv sync
```

### 3 — Register the Jupyter kernel in VS Code

```bash
uv run python -m ipykernel install --user \
  --name dogs-vs-cats-app \
  --display-name "Python (dogs-vs-cats-app)"
```

Then open `dogs_vs_cats_training.ipynb`, click **Select Kernel → Python Environments → Enter interpreter path** and paste:

```
<path-to-repo>/dogs-vs-cats-app/.venv/bin/python
```

### 4 — Train the model

Run all cells in `dogs_vs_cats_training.ipynb`. The final cell saves the model:

```python
model.save("model/dogs_vs_cats_transfer.keras")
```

---

## Running the App

Open **two terminal tabs** from inside the `dogs-vs-cats-app` directory.

**Terminal 1 — Backend:**

```bash
cd dogs-vs-cats-app
uv run uvicorn backend.app:app --reload
```

API starts at `http://127.0.0.1:8000`. Interactive docs at `http://127.0.0.1:8000/docs`.

**Terminal 2 — Frontend:**

```bash
cd dogs-vs-cats-app
uv run streamlit run frontend/streamlit_app.py
```

Open `http://localhost:8501` in your browser and upload any cat or dog photo.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/predict` | Upload image, receive prediction |

**Example response:**

```json
{
  "predicted_class": "Cat",
  "confidence": 94.31,
  "all_probabilities": {
    "Cat": 94.31,
    "Dog": 5.69
  }
}
```

---

## Training Results

| Epoch | Train Accuracy | Val Accuracy | Train Loss | Val Loss |
|---|---|---|---|---|
| Baseline (5 epochs) | 99.98% | 66.78% | 0.0068 | 1.1955 |
| Transfer Learning | ~97% | ~94% | Low | Stable |

---

## Why Transfer Learning Works Here

MobileNetV2 was trained on ImageNet — 1.2 million images across 1,000 classes. It already knows how to detect:
- Fur and skin textures
- Ear shapes, eyes, snouts
- Animal body structures

Freezing the base means none of those 3.4M parameters change during training. Only the 400K parameters in the custom head are updated — far less overfitting risk on a 6,000-image dataset.

---

## Dependencies

```toml
requires-python = ">=3.11"

dependencies = [
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.29.0",
    "streamlit>=1.33.0",
    "tensorflow>=2.16.0",
    "pillow>=10.3.0",
    "numpy>=1.26.0",
    "python-multipart>=0.0.9",
    "requests>=2.31.0",
    "ipykernel>=7.2.0",
    "matplotlib>=3.10.9",
    "scikit-learn>=1.8.0",
    "seaborn>=0.13.2",
]
```
