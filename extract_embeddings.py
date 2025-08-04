import os
import numpy as np
from utils import extract_embedding

data_dir = "data"
X, y = [], []
label_map = {}
label_counter = 0

for speaker in sorted(os.listdir(data_dir)):
    speaker_path = os.path.join(data_dir, speaker)
    if not os.path.isdir(speaker_path): continue

    if speaker not in label_map:
        label_map[speaker] = label_counter
        label_counter += 1

    for file in os.listdir(speaker_path):
        if file.endswith(".wav"):
            path = os.path.join(speaker_path, file)
            emb = extract_embedding(path)
            X.append(emb)
            y.append(label_map[speaker])

np.save("embeddings.npy", np.stack(X))
np.save("labels.npy", np.array(y))
np.save("label_map.npy", label_map)
print("Embeddings and labels saved.")
