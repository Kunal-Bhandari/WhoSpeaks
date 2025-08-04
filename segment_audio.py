from pydub import AudioSegment
import math
import os

def split_audio_into_chunks(audio_path, chunk_length_sec=10, output_folder="output_clips"):
    """
    Splits an MP3 audio file into WAV chunks of specified length.

    Args:
        audio_path (str): Path to the input audio file (.mp3).
        chunk_length_sec (int): Desired length of each chunk in seconds.
        output_folder (str): Folder to save the output .wav clips.
    """
    try:
        audio = AudioSegment.from_file(audio_path, format="mp3")
    except Exception as e:
        print(f"❌ Error loading audio file: {e}")
        return

    chunk_length_ms = chunk_length_sec * 1000  # pydub uses milliseconds
    total_length_ms = len(audio)
    num_chunks = math.ceil(total_length_ms / chunk_length_ms)

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for i in range(num_chunks):
        start_time = i * chunk_length_ms
        end_time = min((i + 1) * chunk_length_ms, total_length_ms)
        chunk = audio[start_time:end_time]

        output_filename = os.path.join(output_folder, f"clip_{i+1}.wav")
        chunk.export(output_filename, format="wav")
        print(f"✅ Exported: {output_filename}")

# Example usage:
if __name__ == "__main__":
    input_audio_file = "audio.mp3"  # Replace with your actual file path
    split_audio_into_chunks(input_audio_file, chunk_length_sec=10)
