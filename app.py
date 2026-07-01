import streamlit as st
import cv2
import numpy as np
import torch

from models.unet_model import get_model
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

# ==========================================
# PAGE SETTINGS
# ==========================================
st.set_page_config(
    page_title="Cloud Removal AI",
    page_icon="🌤",
    layout="centered"
)

# ==========================================
# LOAD MODEL
# ==========================================
@st.cache_resource
def load_model():
    model = get_model()
    model.load_state_dict(
        torch.load(
            "best_model.pth",
            map_location="cpu"
        )
    )
    model.eval()
    return model

model = load_model()

# ==========================================
# TITLE
# ==========================================
st.markdown(
    """
    <h1 style="text-align:center;">
        🌤 Cloud Removal AI
    </h1>

    <p style="text-align:center;
              font-size:18px;
              color:gray;">
        Upload a cloudy satellite image and generate a cloud-reduced image.
    </p>
    """,
    unsafe_allow_html=True
)

# ==========================================
# FILE UPLOAD
# ==========================================
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    with st.spinner("🔄 Removing clouds... Please wait..."):

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        original = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        resized = cv2.resize(
            original,
            (256, 256)
        )

        inp = resized.astype(np.float32) / 255.0

        inp_tensor = torch.tensor(
            inp,
            dtype=torch.float32
        ).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            output = model(inp_tensor)
            output = torch.sigmoid(output)

        output = (
            output.squeeze()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        output = np.clip(output, 0, 1)

    # ==========================================
    # SHOW IMAGES
    # ==========================================
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            resized,
            caption="Cloudy Image",
            width="stretch"
        )

    with col2:
        st.image(
            output,
            caption="Predicted Image",
            width="stretch"
        )

    # ==========================================
    # METRICS
    # ==========================================
    psnr = peak_signal_noise_ratio(
        resized.astype(np.float32) / 255.0,
        output,
        data_range=1.0
    )

    ssim = structural_similarity(
        resized.astype(np.float32) / 255.0,
        output,
        channel_axis=2,
        data_range=1.0
    )

    st.markdown("## 📊 Performance Metrics")

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric(
            "PSNR",
            f"{psnr:.2f} dB"
        )

    with metric2:
        st.metric(
            "SSIM",
            f"{ssim:.4f}"
        )

    # ==========================================
    # DOWNLOAD
    # ==========================================
    output_uint8 = (
        output * 255
    ).astype(np.uint8)

    success, img_encoded = cv2.imencode(
        ".png",
        cv2.cvtColor(
            output_uint8,
            cv2.COLOR_RGB2BGR
        )
    )

    if success:
        st.download_button(
            label="📥 Download Predicted Image",
            data=img_encoded.tobytes(),
            file_name="cloud_removed.png",
            mime="image/png"
        )

    st.success("✅ Cloud removal completed successfully!")


st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:gray;">
        <h4> Developed for Bharatiya Antariksh Hackathon 2026 
        <p>Cloud Removal using Deep Learning (U-Net + ResNet34)</p>
    </div>
    """,
    unsafe_allow_html=True
)