import torch
from pathlib import Path
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


class WhisperTranscriber:
    def __init__(self, model_id: str = "openai/whisper-large-v3"):
        """
        Initialize Whisper model from HuggingFace.

        Args:
            model_id: HuggingFace model ID (e.g., "openai/whisper-large-v3"
                     or your finetuned model like "username/whisper-finetuned")
        """
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        print(f"Loading Whisper model: {model_id}")
        print(f"Using device: {self.device}")

        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True
        )
        self.model.to(self.device)

        self.processor = AutoProcessor.from_pretrained(model_id)

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=self.torch_dtype,
            device=self.device,
            return_timestamps="word",  # Get word-level timestamps
        )

        print(f"Whisper model {model_id} loaded successfully")

    def transcribe(self, audio_path: str, language: str = None):
        """
        Transcribe audio file using Whisper.

        Args:
            audio_path: Path to audio file
            language: Optional language code (e.g., "cy" for Welsh, "en" for English)

        Returns:
            dict with transcription results including timestamps
        """
        generate_kwargs = {}
        if language:
            generate_kwargs["language"] = language

        print(f"[Whisper] Transcribing {audio_path}")
        result = self.pipe(
            str(audio_path),
            generate_kwargs=generate_kwargs,
            return_timestamps="word"
        )

        print(f"[Whisper] Transcription complete")
        return result
