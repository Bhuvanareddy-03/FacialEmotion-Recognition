# app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from detect_emotion import detect_emotion
import matplotlib.pyplot as plt

st.title("Facial Emotion Recognition 🎭")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    image_np = np.array(image.convert('RGB'))
    image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    results = detect_emotion(image_cv)
    if results:
        for emotion, prediction in results:
            st.subheader(f"Detected Emotion: {emotion}")
            fig, ax = plt.subplots()
            ax.bar(['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral'], prediction)
            st.pyplot(fig)
    else:
        st.warning("No face detected.")