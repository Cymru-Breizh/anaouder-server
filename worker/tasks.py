import os
import subprocess
from pathlib import Path
from xml.dom import minidom

from anaouder.asr.models import get_latest_model
from audio_utils import prepare_audio
from celery import Celery
from json_conversion import convert_from_json
from speech_to_text_tasks import SpeechToTextTask

# was 'redis://redis:6379/0'
REDIS_HOST = os.environ.get("REDIS_HOST")
REDIS_PORT = os.environ.get("REDIS_PORT")
BACKEND_CONN_URI = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"
BROKER_CONN_URI = BACKEND_CONN_URI

#
app = Celery(
    "tasks",
    broker=BROKER_CONN_URI,
    backend=BACKEND_CONN_URI,
)


#
# @todo - figure out a way to get whisper special tokens..
# in HF: transcription = processor.decode(predicted_ids, skip_special_tokens=True) # if False, then we see whisper tokens.
#
@app.task(
    name="speech_to_text",
    ignore_result=False,
    bind=True,
    base=SpeechToTextTask,
    serializer="json",
)
def speech_to_text(self, audio_file_path: str, engine: str = None, model_id: str = None, language: str = None):
    """
    Transcribe audio file to text.

    Args:
        audio_file_path: Path to the audio file
        engine: Optional engine selection ("vosk" or "whisper"). If None, uses default from env.
        model_id: Optional Whisper model ID from HuggingFace. If None, uses default.
        language: Optional language code (e.g., "cy", "en"). If None, uses default or auto-detect.

    Returns:
        Dictionary with transcription results
    """
    print(f"Task speech to text for {audio_file_path} received")
    print(f"Engine: {engine or 'default'}, Model: {model_id or 'default'}, Language: {language or 'default'}")

    audio_id = Path(audio_file_path).stem
    wav_audio_file_path = prepare_audio(audio_file_path)
    json_file_path = wav_audio_file_path.with_suffix(".json")

    # Get transcriber based on runtime parameters (or use defaults)
    transcriber = self.get_transcriber(engine=engine, model_id=model_id, language=language)

    print(f"Running transcription with {transcriber.name}")
    print(f"Writing to {json_file_path}")

    try:
        transcription_metadata = transcriber.transcribe(
            audio_path=wav_audio_file_path,
            output_json_path=json_file_path
        )
        print(f"Transcription metadata: {transcription_metadata}")
    except Exception as e:
        print(f"Transcription failed: {e}")
        raise RuntimeError(f"Transcription failed with {transcriber.name}: {e}")

    print("Converting from JSON")
    formats = convert_from_json(json_file_path)
    for format, content in formats.items():
        if format == "json":
            continue
        output_path = wav_audio_file_path.with_suffix(f".{format}")
        print(f"Writing to {output_path}")
        output_path.write_text(content)

    eaf_file_path = wav_audio_file_path.with_suffix(".eaf")
    print("Patching the ELAN file")
    doc = minidom.parseString(eaf_file_path.read_text())
    media_descriptor = doc.getElementsByTagName("MEDIA_DESCRIPTOR")[0]
    media_descriptor.setAttribute(
        "MEDIA_URL",
        f"https://stt-br.techiaith.cymru/api/get_wav/?stt_id={wav_audio_file_path.stem}",
    )
    media_descriptor.removeAttribute("RELATIVE_MEDIA_URL")
    eaf_file_path.write_bytes(doc.toxml(encoding="UTF-8"))
    print(f"Saved output to {eaf_file_path}")

    # Return some stuff including which engine was used
    result = {
        "id": audio_id,
        "version": 2,
        "success": True,
        "engine": transcriber.name,
        **transcription_metadata
    }
    return result
