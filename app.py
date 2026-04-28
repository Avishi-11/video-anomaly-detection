import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt

from utils.video_utils import extract_frames, load_frame_sequences
from models.anomaly_model import CNN_LSTM_Autoencoder

st.set_page_config(page_title="Video Anomaly Detection", layout="centered")

st.title("🎥 Video Anomaly Detection System")
st.write("Upload a video and detect abnormal segments using AI.")

uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    os.makedirs("ui/uploads", exist_ok=True)
    os.makedirs("ui/frames", exist_ok=True)

    video_path = "ui/uploads/test_video.mp4"
    with open(video_path, "wb") as f:
        f.write(uploaded_file.read())

    st.success("Video uploaded successfully!")
    st.video(video_path)

    if st.button("🚀 Run Anomaly Detection"):

        st.write("Extracting frames...")
        extract_frames(video_path, "ui/frames")

        st.write("Creating sequences...")
        sequences = load_frame_sequences("ui/frames")

        X = torch.tensor(sequences).permute(0,1,4,2,3)

        st.write("Loading model...")
        model = CNN_LSTM_Autoencoder()
        model.load_state_dict(torch.load("models/anomaly_model.pth", map_location="cpu"))
        model.eval()

        st.write("Detecting anomalies...")
        criterion = nn.MSELoss(reduction='none')
        scores = []

        with torch.no_grad():
            for i in range(len(X)):
                batch = X[i:i+1]
                output = model(batch)
                target = batch[:, -1]
                loss = criterion(output, target)
                score = loss.mean().item()
                scores.append(score)

        scores = np.array(scores)
        threshold = scores.mean() + 1.5 * scores.std()
        anomalies = np.where(scores > threshold)[0]

        st.subheader("📊 Anomaly Score Graph")
        fig, ax = plt.subplots()
        ax.plot(scores, label="Anomaly Score")
        ax.axhline(threshold, color='r', linestyle='--', label="Threshold")
        ax.set_xlabel("Frame Sequence")
        ax.set_ylabel("Reconstruction Error")
        ax.legend()
        st.pyplot(fig)

        st.subheader("🚨 Detection Result")

        if len(anomalies) == 0:
            st.success("No anomalies detected. Video appears NORMAL ✅")
        else:
            st.error("Anomalies detected!")
            st.write("Anomaly positions (approximate frame sequences):")
            st.write(anomalies.tolist())
