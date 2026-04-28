import cv2
import os

def extract_frames(video_path, output_folder, size=(224, 224)):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, size)
        cv2.imwrite(os.path.join(output_folder, f"{count}.jpg"), frame)
        count += 1

    cap.release()
    print(f"[INFO] Extracted {count} frames to {output_folder}")


import numpy as np

def load_frame_sequences(folder_path, sequence_length=8, size=(112,112), max_sequences=100):
    frames = sorted(os.listdir(folder_path), key=lambda x: int(x.split(".")[0]))
    sequences = []

    for i in range(0, len(frames) - sequence_length):
        if len(sequences) >= max_sequences:
            break

        seq = []
        for j in range(sequence_length):
            img_path = os.path.join(folder_path, frames[i + j])
            img = cv2.imread(img_path)
            img = cv2.resize(img, size)
            img = img / 255.0
            seq.append(img.astype(np.float32))

        sequences.append(seq)

    return np.array(sequences, dtype=np.float32)
