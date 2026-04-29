import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

CLASS_EMOJI = {
    "Cat": "🐱",
    "Dog": "🐶",
}

st.set_page_config(
    page_title="Dogs vs Cats Classifier",
    page_icon="🐾",
    layout="centered",
)

st.title("Dogs vs Cats Classifier")
st.markdown(
    "Upload a photo of a **cat or dog** and the model will predict which one it is. "
    "Powered by **MobileNetV2** transfer learning — ~94% validation accuracy."
)
st.divider()

with st.expander("How it works"):
    st.markdown(
        """
- The model uses **MobileNetV2** pretrained on ImageNet (1.2M images, 1,000 classes)
- The base is frozen — only a small classification head was trained on 6,000 cat/dog images
- Input images are resized to **224×224 RGB** before inference
- Output: probability of dog (sigmoid) → above 0.5 = Dog, below = Cat
        """
    )

st.divider()

uploaded_file = st.file_uploader(
    "Choose an image (JPG, PNG, or BMP)",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is not None:
    col1, col2 = st.columns([1, 2])

    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_column_width=True)

    with col2:
        with st.spinner("Classifying..."):
            uploaded_file.seek(0)
            try:
                response = requests.post(
                    API_URL,
                    files={"file": (uploaded_file.name, uploaded_file.read(), uploaded_file.type)},
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()

                predicted = result["predicted_class"]
                confidence = result["confidence"]
                all_probs = result["all_probabilities"]

                emoji = CLASS_EMOJI.get(predicted, "🐾")
                st.success(f"**Prediction: {emoji} {predicted}**")
                st.metric("Confidence", f"{confidence}%")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the API. Make sure the backend is running.")
                all_probs = None
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                all_probs = None

    if all_probs is not None:
        st.divider()
        st.subheader("Class probabilities")
        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
        for name, prob in sorted_probs:
            emoji = CLASS_EMOJI.get(name, "")
            st.progress(
                int(prob),
                text=f"{emoji} {name}: {prob}%",
            )

st.divider()
st.caption("Dogs vs Cats · MobileNetV2 Transfer Learning · ~94% validation accuracy · Built with FastAPI + Streamlit")
