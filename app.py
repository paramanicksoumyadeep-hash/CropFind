import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌾",
    layout="wide"
)

st.markdown(
    """
    <style>
    .card {
        background-color: #0e1117;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #2c2f36;
        margin-bottom: 20px;
    }
    .big-title {
        font-size: 36px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="big-title">🌱 Smart Crop Advisor</div>', unsafe_allow_html=True)
st.caption("AI-powered crop recommendation & image-based crop detection")

# -------------------------------------------------
# CACHE LOADERS (PREVENT RELOAD FLICKER)
# -------------------------------------------------
@st.cache_data
def load_crop_data():
    return pd.read_csv("Crop_recommendation.csv")

@st.cache_resource
def load_models():
    crop_df = load_crop_data()

    X = crop_df.drop("label", axis=1)
    y = crop_df["label"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y_encoded)

    image_model = load_model("crop_image_model.h5")

    return model, le, image_model

model_crop, label_encoder, image_model = load_models()

CLASS_NAMES = [
    "rice", "wheat", "maize", "banana", "cotton",
    "sugarcane", "tea", "coffee-plant", "tomato",
    "sunflower", "soyabean", "jowar", "gram"
]

# -------------------------------------------------
# TABS
# -------------------------------------------------
tab1, tab2 = st.tabs(["🌾 Crop Recommendation", "📷 Crop Detection"])

# =================================================
# TAB 1 – CROP RECOMMENDATION
# =================================================
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    with st.form("crop_form"):
        st.subheader("Soil & Climate Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            N = st.number_input("Nitrogen (N)", 0, 150, 50)
            P = st.number_input("Phosphorus (P)", 0, 150, 40)
            K = st.number_input("Potassium (K)", 0, 150, 40)

        with col2:
            temperature = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
            humidity = st.number_input("Humidity (%)", 0.0, 100.0, 70.0)

        with col3:
            ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
            rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 100.0)

        submitted = st.form_submit_button("🌱 Recommend Crop")

    if submitted:
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        pred = model_crop.predict(input_data)
        crop_name = label_encoder.inverse_transform(pred)[0]

        st.success(f"✅ **Recommended Crop:** {crop_name.upper()}")

    st.markdown('</div>', unsafe_allow_html=True)

# =================================================
# TAB 2 – IMAGE CROP DETECTION
# =================================================
with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("Upload Crop Image")

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False
    )

    detect = st.button("📸 Detect Crop")

    if uploaded_image and detect:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, width=300)

        img = image.resize((224, 224))
        img = img_to_array(img)
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)

        prediction = image_model.predict(img)
        crop_detected = CLASS_NAMES[np.argmax(prediction)]

        st.success(f"🌿 **Detected Crop:** {crop_detected.upper()}")

    st.markdown('</div>', unsafe_allow_html=True)