import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import requests
import os

# --- Dice Coefficient and Loss ---
smooth = 1e-15
def dice_coef(y_true, y_pred):
    y_true = tf.keras.layers.Flatten()(y_true)
    y_pred = tf.keras.layers.Flatten()(y_pred)
    intersection = tf.reduce_sum(y_true * y_pred)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

# --- Dropbox Model URL ---
model_url = "https://www.dropbox.com/s/ci9go9wim9xxf3clukagc/BHAI_MERA_model.h5?dl=1"
model_path = "BHAI_MERA_model.h5"

# Download model if it doesn't exist
if not os.path.exists(model_path):
    with st.spinner("⏳ Downloading segmentation model..."):
        response = requests.get(model_url)
        with open(model_path, "wb") as f:
            f.write(response.content)
    st.success("✅ Model downloaded successfully!")

# --- Load model ---
@st.cache_resource
def load_segmentation_model():
    model = load_model(model_path, custom_objects={
        'dice_loss': dice_loss,
        'dice_coef': dice_coef
    })
    model.compile(loss=dice_loss, optimizer=Adam(1e-4), metrics=[dice_coef, 'accuracy'])
    return model

model = load_segmentation_model()

# --- Mask Prediction ---
def generate_mask_overlay(image):
    image_resized = cv2.resize(image, (256, 256))
    x = image_resized / 255.0
    x = np.expand_dims(x, axis=0)

    y_pred = model.predict(x, verbose=0)[0]
    y_pred = np.squeeze(y_pred, axis=-1)
    y_pred = (y_pred >= 0.5).astype(np.uint8)

    mask_rgb = np.zeros_like(image_resized)
    mask_rgb[y_pred == 1] = [255, 0, 0]  # Red overlay

    overlay = cv2.addWeighted(image_resized, 1.0, mask_rgb, 0.5, 0)
    return overlay, image_resized

# --- Streamlit Interface ---
st.set_page_config(
    page_title="Brain Tumor Segmentation",
    page_icon="🧠",
    layout="wide",
)

# --- Header ---
st.markdown("""
    <div style="text-align:center">
        <h1 style="color:#4B0082;">🧠 Brain Tumor Segmentation</h1>
        <p style="font-size:18px; color:#555;">
            Upload an MRI image to visualize the predicted tumor region.
        </p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- File uploader ---
uploaded_file = st.file_uploader(
    "📂 Choose an MRI image (jpg, jpeg, png)",
    type=["jpg", "jpeg", "png"],
    help="The app will generate a segmentation mask overlay automatically."
)

# --- Display images ---
if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    with st.spinner("🔍 Processing image..."):
        overlay, resized_img = generate_mask_overlay(image)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.image(
            cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
            caption='Overlay Image',
            use_column_width=True
        )
        st.markdown("<p style='text-align:center; color:#4B0082;'>Predicted Mask Overlay</p>", unsafe_allow_html=True)

    with col2:
        st.image(
            cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB),
            caption='Resized Input Image',
            use_column_width=True
        )
        st.markdown("<p style='text-align:center; color:#4B0082;'>Resized Input</p>", unsafe_allow_html=True)

# --- Footer ---
st.markdown("---")
st.markdown("<p style='text-align:center; color:#888;'>Developed with 💜 by Your Name</p>", unsafe_allow_html=True)
