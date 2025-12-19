# voice_of_the_patient.py
# Local Whisper STT + microphone recording (Free version)

from dotenv import load_dotenv

load_dotenv()

import logging
import os
from io import BytesIO
import speech_recognition as sr
from pydub import AudioSegment
import whisper

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# =======================
# Step 1: Record audio
# =======================
def record_audio(file_path, timeout=20, phrase_time_limit=None):
    """
    Record audio from the microphone and save it as an MP3 file.

    Args:
        file_path (str): Path to save recorded audio
        timeout (int): Max seconds to wait for phrase start
        phrase_time_limit (int): Max seconds for phrase
    """
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            logging.info("Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logging.info("Start speaking now...")

            audio_data = recognizer.listen(
                source, timeout=timeout, phrase_time_limit=phrase_time_limit
            )
            logging.info("Recording complete.")

            # Convert to MP3
            wav_data = audio_data.get_wav_data()
            audio_segment = AudioSegment.from_wav(BytesIO(wav_data))
            audio_segment.export(file_path, format="mp3", bitrate="128k")

            logging.info(f"Audio saved to {file_path}")

    except Exception as e:
        logging.error(f"An error occurred while recording audio: {e}")


# =======================
# Step 2: Transcribe audio (local Whisper)
# =======================
def transcribe_with_whisper(audio_filepath, model_name="medium"):
    """
    Transcribe audio file to text using local Whisper model.

    Args:
        audio_filepath (str): Path to MP3/WAV audio
        model_name (str): Whisper model size ("tiny", "base", "small", "medium", "large")

    Returns:
        str: Transcribed text
    """
    logging.info(f"Loading Whisper model: {model_name}...")
    model = whisper.load_model(model_name)
    logging.info("Transcribing audio...")
    result = model.transcribe(audio_filepath)
    return result["text"]


# =======================
# Example usage
# =======================
if __name__ == "__main__":
    audio_filepath = "patient_voice_test_for_patient.mp3"

    # Uncomment to record new audio
    # record_audio(file_path=audio_filepath)

    # Transcribe audio
    transcription = transcribe_with_whisper(audio_filepath)
    print("Transcription:", transcription)
