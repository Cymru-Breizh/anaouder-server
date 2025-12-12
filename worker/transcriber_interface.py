"""
Unified interface for different speech-to-text transcription engines.
Supports both Vosk/Kaldi (via adskrivan) and Whisper models.
"""
import json
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any


class BaseTranscriber(ABC):
    """Abstract base class for transcription engines."""

    @abstractmethod
    def transcribe(self, audio_path: Path, output_json_path: Path) -> Dict[str, Any]:
        """
        Transcribe audio file and save results to JSON.

        Args:
            audio_path: Path to the audio file (WAV format)
            output_json_path: Path where JSON output should be saved

        Returns:
            Dictionary with transcription metadata
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of this transcriber."""
        pass


class VoskKaldiTranscriber(BaseTranscriber):
    """Transcriber using Vosk/Kaldi via adskrivan."""

    def __init__(self, model_path: Path):
        """
        Initialize Vosk/Kaldi transcriber.

        Args:
            model_path: Path to the Vosk/Kaldi model directory
        """
        self.model_path = model_path

    @property
    def name(self) -> str:
        return "vosk-kaldi"

    def transcribe(self, audio_path: Path, output_json_path: Path) -> Dict[str, Any]:
        """
        Transcribe using adskrivan (Vosk/Kaldi).

        Args:
            audio_path: Path to the audio file
            output_json_path: Path where JSON output should be saved

        Returns:
            Dictionary with transcription metadata
        """
        print(f"[Vosk/Kaldi] Running adskrivan on {audio_path}")

        process = subprocess.Popen(
            [
                "adskrivan",
                *("-m", str(self.model_path)),
                *("--set-ffmpeg-path", "/usr/bin/ffmpeg"),
                *("-t", "json"),
                *("-o", str(output_json_path)),
                str(audio_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        output, err = process.communicate()

        print(output.decode())
        print(err.decode())

        if process.returncode != 0:
            raise RuntimeError(
                f"sub-process call to adskrivan returned a non-zero return code ({process.returncode})"
            )

        print(f"[Vosk/Kaldi] Transcription complete, saved to {output_json_path}")

        return {
            "engine": self.name,
            "model": str(self.model_path),
            "success": True,
        }


class WhisperTranscriber(BaseTranscriber):
    """Transcriber using HuggingFace Whisper models."""

    _instance = None  # Class-level singleton to cache loaded model

    def __init__(self, model_id: str = "openai/whisper-large-v3", language: str = None):
        """
        Initialize Whisper transcriber.

        Args:
            model_id: HuggingFace model ID
            language: Optional language code (e.g., "cy", "en")
        """
        self.model_id = model_id
        self.language = language

        # Lazy load the actual Whisper model
        self._whisper = None

    @property
    def name(self) -> str:
        return "whisper"

    def _ensure_loaded(self):
        """Lazy load Whisper model on first use."""
        if WhisperTranscriber._instance is None:
            from whisper_transcribe import WhisperTranscriber as WhisperModel
            WhisperTranscriber._instance = WhisperModel(self.model_id)
        self._whisper = WhisperTranscriber._instance

    def transcribe(self, audio_path: Path, output_json_path: Path) -> Dict[str, Any]:
        """
        Transcribe using Whisper.

        Args:
            audio_path: Path to the audio file
            output_json_path: Path where JSON output should be saved

        Returns:
            Dictionary with transcription metadata
        """
        self._ensure_loaded()

        print(f"[Whisper] Transcribing {audio_path}")
        result = self._whisper.transcribe(str(audio_path), language=self.language)

        # Convert Whisper output to JSON format compatible with existing pipeline
        json_data = self._whisper_to_json(result, audio_path.stem)

        # Save JSON output
        output_json_path.write_text(json.dumps(json_data, indent=2, ensure_ascii=False))

        print(f"[Whisper] Transcription complete, saved to {output_json_path}")

        return {
            "engine": self.name,
            "model": self.model_id,
            "language": self.language,
            "success": True,
        }

    def _whisper_to_json(self, whisper_result: Dict[str, Any], audio_id: str) -> Dict[str, Any]:
        """
        Convert Whisper pipeline output to JSON format compatible with adskrivan output.

        Args:
            whisper_result: Output from Whisper pipeline
            audio_id: Audio file identifier

        Returns:
            JSON-compatible dictionary
        """
        segments = []

        # Extract word-level or chunk-level timestamps
        if "chunks" in whisper_result:
            for chunk in whisper_result["chunks"]:
                timestamp = chunk.get("timestamp", [0, 0])
                segments.append({
                    "start": timestamp[0] if timestamp[0] is not None else 0,
                    "end": timestamp[1] if timestamp[1] is not None else 0,
                    "text": chunk["text"].strip(),
                    "confidence": 1.0,  # Whisper doesn't provide confidence scores
                })
        else:
            # Fallback if no word-level timestamps available
            segments.append({
                "start": 0,
                "end": 0,
                "text": whisper_result.get("text", ""),
                "confidence": 1.0,
            })

        return {
            "audio_id": audio_id,
            "segments": segments,
            "text": whisper_result.get("text", ""),
            "engine": "whisper",
            "model": self.model_id,
        }


def get_transcriber(engine: str = "vosk", **kwargs) -> BaseTranscriber:
    """
    Factory function to create the appropriate transcriber.

    Args:
        engine: "vosk" or "whisper"
        **kwargs: Engine-specific parameters

    Returns:
        BaseTranscriber instance

    Examples:
        # Vosk/Kaldi
        transcriber = get_transcriber("vosk", model_path=Path("/models/vosk-model"))

        # Whisper
        transcriber = get_transcriber("whisper", model_id="openai/whisper-large-v3", language="cy")
    """
    engine = engine.lower()

    if engine in ("vosk", "kaldi", "vosk-kaldi"):
        model_path = kwargs.get("model_path")
        if not model_path:
            raise ValueError("model_path is required for Vosk/Kaldi transcriber")
        return VoskKaldiTranscriber(model_path=model_path)

    elif engine == "whisper":
        model_id = kwargs.get("model_id", "openai/whisper-large-v3")
        language = kwargs.get("language")
        return WhisperTranscriber(model_id=model_id, language=language)

    else:
        raise ValueError(f"Unknown transcription engine: {engine}. Use 'vosk' or 'whisper'")
