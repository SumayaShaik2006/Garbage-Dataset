import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

# Set constants
IMG_SIZE = 128
MODEL_PATH = 'garbage_classifier_model.h5'
DATASET_DIR = 'Dataset'  # Used to get class names

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Get class names from Dataset folder
class_names = sorted(os.listdir(DATASET_DIR))

# Streamlit app title
st.title("🗑️ Garbage Image Classifier")

# Upload image
uploaded_file = st.file_uploader("Upload an image of garbage to classify", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_column_width=True)

    # Preprocess image
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    # Show result
    st.markdown(f"### 🧠 Prediction: **{predicted_class}**")
    st.markdown(f"### 🔢 Confidence: **{confidence:.2%}**")
