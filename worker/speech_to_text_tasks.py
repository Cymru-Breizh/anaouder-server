import os
from pathlib import Path

from anaouder.asr.models import _download, get_latest_model

from celery import Task
from transcriber_interface import get_transcriber


class SpeechToTextTask(Task):
    """
    Abstraction of Celery's Task class to support loading ML model.
    Supports both Vosk/Kaldi and Whisper transcription engines.
    Supports runtime engine selection per request.
    """

    abstract = True
    _vosk_transcriber = None
    _whisper_transcribers = {}  # Cache multiple Whisper models

    def __init__(self):
        super().__init__()

        # Get default transcription engine from environment variable
        self.default_engine = os.environ.get("ASR_ENGINE", "vosk").lower()

        # Vosk/Kaldi configuration
        self.vosk_model_path = Path("/models") / get_latest_model()
        if not self.vosk_model_path.exists():
            _download(get_latest_model(), "/models")

        # Default Whisper configuration
        self.default_whisper_model_id = os.environ.get(
            "WHISPER_MODEL_ID",
            "openai/whisper-large-v3"
        )
        self.default_whisper_language = os.environ.get("ASR_LANGUAGE", None)

    def __call__(self, *args, **kwargs):
        """
        Load model on first call (i.e. first task processed)
        Avoids the need to load model on each task request
        """
        return self.run(*args, **kwargs)

    def get_transcriber(self, engine=None, model_id=None, language=None):
        """
        Get transcriber for the specified engine and configuration.
        Caches transcribers to avoid reloading models.

        Args:
            engine: "vosk" or "whisper" (None = use default)
            model_id: HuggingFace model ID for Whisper (None = use default)
            language: Language code (None = use default or auto-detect)

        Returns:
            Transcriber instance
        """
        # Use defaults if not specified
        if engine is None:
            engine = self.default_engine
        engine = engine.lower()

        # Vosk/Kaldi transcriber
        if engine in ("vosk", "kaldi", "vosk-kaldi"):
            if self._vosk_transcriber is None:
                print(f"Initializing Vosk/Kaldi transcriber with model: {self.vosk_model_path}")
                self._vosk_transcriber = get_transcriber("vosk", model_path=self.vosk_model_path)
            return self._vosk_transcriber

        # Whisper transcriber
        elif engine == "whisper":
            if model_id is None:
                model_id = self.default_whisper_model_id
            if language is None:
                language = self.default_whisper_language

            # Cache key for this specific Whisper configuration
            cache_key = f"{model_id}:{language or 'auto'}"

            if cache_key not in self._whisper_transcribers:
                print(f"Initializing Whisper transcriber with model: {model_id}, language: {language}")
                self._whisper_transcribers[cache_key] = get_transcriber(
                    "whisper",
                    model_id=model_id,
                    language=language
                )
            return self._whisper_transcribers[cache_key]

        else:
            raise ValueError(f"Unknown ASR engine: {engine}. Use 'vosk' or 'whisper'")

    @property
    def transcriber(self):
        """Get the default transcriber instance."""
        return self.get_transcriber()
