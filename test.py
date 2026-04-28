import torch
import torch.nn as nn
import numpy as np
import cv2
import os

from utils.video_utils import extract_frames, load_frame_sequences
from models.anomaly_model import CNN_LSTM_Autoencoder

# Paths
TEST_VIDEO = "data/test/test1.mp4"
FRAMES_DIR = "data/test/frames_test1"

# Step 1: Extract frames
extract_frames(TEST_VIDEO, FRAMES_DIR)

# Step 2: Load sequences
sequences = load_frame_sequences(FRAMES_DIR)

X = torch.tensor(sequences).permute(0,1,4,2,3)

# Step 3: Load trained model
model = CNN_LSTM_Autoencoder()
model.load_state_dict(torch.load("models/anomaly_model.pth"))
model.eval()

# Step 4: Detect anomalies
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

# Step 5: Threshold
threshold = scores.mean() + 2*scores.std()

print("Threshold:", threshold)
print("Scores sample:", scores[:10])

anomalies = scores > threshold
print("Anomalies detected at frames:", np.where(anomalies)[0])
