"""Aplikasi web Streamlit untuk deteksi X-ray dan visualisasi Grad-CAM."""

import numpy as np
from PIL import Image
import streamlit as st
import torch
from torchvision import transforms

from gradcam import GradCAM
from model import load_model

st.set_page_config(page_title="X-ray AI Detection", layout="centered")

st.title("AI Deteksi Penyakit dari X-ray")
st.caption("⚠️ AI ini hanya sebagai decision support, bukan diagnosis final.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def get_predictor(device_type: str):
    """Memuat model dan GradCAM sekali saja ke memori cache."""
    target_device = torch.device(device_type)
    xray_model = load_model(device=target_device)
    target_layer = xray_model.model.features[-1]
    cam_generator = GradCAM(xray_model, target_layer)
    return xray_model, cam_generator


MODEL, CAM_GENERATOR = get_predictor(DEVICE.type)

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

LABELS = ["Normal", "Tuberculosis"]

uploaded_file = st.file_uploader("Upload gambar X-ray", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar X-ray", width=300)

    input_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = MODEL(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)

    pred_idx = int(pred.item())
    conf_pct = float(confidence.item()) * 100.0

    st.subheader("Hasil Prediksi")
    st.write(f"**Prediksi:** {LABELS[pred_idx]}")
    st.write(f"**Confidence:** {conf_pct:.2f}%")

    cam = CAM_GENERATOR.generate(input_tensor, pred_idx, out_size=(224, 224))
    cam_norm = np.clip(cam, 0.0, 1.0)

    red = np.clip(cam_norm * 2.0, 0.0, 1.0)
    green = np.clip(1.0 - np.abs(cam_norm - 0.5) * 2.0, 0.0, 1.0)
    blue = np.clip((0.5 - cam_norm) * 2.0, 0.0, 1.0)
    cam_rgb = np.stack([red, green, blue], axis=-1) * 255.0

    base_rgb = np.asarray(
        image.resize((224, 224), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    heatmap = np.clip(0.6 * base_rgb + 0.4 * cam_rgb, 0.0, 255.0).astype(np.uint8)

    st.subheader("Heatmap (Grad-CAM)")
    st.image(heatmap, caption="Area penting menurut AI", width=300)