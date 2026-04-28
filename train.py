import torch
import torch.nn as nn
import numpy as np

from utils.video_utils import load_frame_sequences
from models.anomaly_model import CNN_LSTM_Autoencoder

# Load data
folder = "data/train/frames_normal1"
sequences = load_frame_sequences(folder)

# Convert to tensor
X = torch.tensor(sequences).permute(0,1,4,2,3)  # B,T,C,H,W

# Model
model = CNN_LSTM_Autoencoder()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 5
batch_size = 4

print("Training started...")

for epoch in range(epochs):
    total_loss = 0
    for i in range(0, len(X), batch_size):
        batch = X[i:i+batch_size]

        output = model(batch)
        target = batch[:, -1]  # last frame

        loss = criterion(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss:.4f}")

# Save model
torch.save(model.state_dict(), "models/anomaly_model.pth")
print("Model saved successfully ✅")




