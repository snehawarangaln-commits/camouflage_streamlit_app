import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.title("Camouflage Object Detection")

# Load model once
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    st.write("🔍 Detecting...")

    results = model.predict(np.array(image))

    # Show result
    result_image = results[0].plot()  # draw boxes
    st.image(result_image, caption="Detection Result", use_column_width=True)
