from speechbrain.inference import SpeakerRecognition
import torchaudio
import torch

# Load ECAPA-TDNN only once
recognizer = SpeakerRecognition.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
SAMPLE_RATE = 16000  # This model uses 16kHz input

def extract_embedding(file_path):
    signal = recognizer.load_audio(file_path)
    print(f"{file_path} — signal shape: {signal.shape}, duration: {signal.shape[-1] / SAMPLE_RATE:.2f}s")

    embedding = recognizer.encode_batch(signal.unsqueeze(0))  # [1, 192]
    return embedding.squeeze().detach().cpu().numpy()
