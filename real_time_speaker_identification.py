import sounddevice as sd
import queue
import numpy as np
import torch
import joblib
from speechbrain.inference import SpeakerRecognition

# === Load pretrained model and classifier ===
recognizer = SpeakerRecognition.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                             savedir="pretrained_models/spkrec-ecapa-voxceleb")
clf = joblib.load("svm_model_speaker_identifier.pkl")
label_map = np.load("label_map.npy", allow_pickle=True).item()
inverse_map = {v: k for k, v in label_map.items()}

# === Settings ===
SAMPLE_RATE = 16000
CHUNK_DURATION = 2  # seconds
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_DURATION
CONFIDENCE_THRESHOLD = 0.75

# === Audio queue and callback ===
q = queue.Queue()

def callback(indata, frames, time, status):
    if status:
        print(status)
    q.put(indata.copy())

def extract_embedding_from_audio(audio_chunk):
    try:
        signal = torch.from_numpy(audio_chunk.T).float()
        if signal.ndim == 1:
            signal = signal.unsqueeze(0)
        embedding = recognizer.encode_batch(signal)
        return embedding.squeeze().detach().cpu().numpy()
    except Exception as e:
        print(f"⚠️ Embedding extraction failed: {e}")
        return None

# === Live loop ===
print("🎙️ Listening... Press Ctrl+C to stop.")

try:
    with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, callback=callback, blocksize=CHUNK_SAMPLES):
        while True:
            audio = q.get()

            if audio.shape[0] < CHUNK_SAMPLES:
                continue  # Skip short audio

            emb = extract_embedding_from_audio(audio)
            if emb is None:
                continue

            probs = clf.predict_proba([emb])[0]
            max_prob = np.max(probs)
            pred_label = np.argmax(probs)

            if max_prob < CONFIDENCE_THRESHOLD:
                print(f"❓ Unknown speaker (confidence: {max_prob:.2f})")

            else:
                speaker_name = inverse_map.get(pred_label, "Unknown")
                print(f"🧑 Speaker: {speaker_name} (confidence: {max_prob:.2f})")

except KeyboardInterrupt:
    print("🛑 Stopped by user.")
except Exception as e:
    print(f"💥 Unexpected error: {e}")
