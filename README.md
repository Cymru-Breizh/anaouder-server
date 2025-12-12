# Speech-to-Text Server

FastAPI-based speech recognition server supporting **runtime engine selection** between Vosk/Kaldi and Whisper models.

## Features

- 🎯 **Runtime Engine Selection** - Choose ASR engine per request
- 🔄 **Multiple Engines** - Vosk/Kaldi and Whisper (with any HuggingFace model)
- 🚀 **Model Caching** - Models stay loaded in memory for fast reuse
- 🎨 **Flexible API** - REST API with optional engine parameters
- 📦 **Docker Ready** - Full Docker Compose setup
- 🔌 **Multiple Output Formats** - JSON, SRT, EAF, TXT, VTT

## Quick Start

### 1. Install Dependencies

```bash
uv sync
```

### 2. Configure Engine (Optional)

Edit `compose.yaml`:

```yaml
worker:
  environment:
    - ASR_ENGINE=vosk           # Default: vosk or whisper
    - WHISPER_MODEL_ID=openai/whisper-large-v3
    - ASR_LANGUAGE=cy           # Optional: language code
```

### 3. Run

```bash
docker compose up -d
```

## Usage

### Basic Transcription (Uses Default Engine)

```bash
curl -X POST http://localhost:5511/transcribe \
  -F "soundfile=@audio.wav"
```

### Runtime Engine Selection

**Use Vosk:**
```bash
curl -X POST http://localhost:5511/transcribe \
  -F "soundfile=@audio.wav" \
  -F "engine=vosk"
```

**Use Whisper:**
```bash
curl -X POST http://localhost:5511/transcribe \
  -F "soundfile=@audio.wav" \
  -F "engine=whisper" \
  -F "model_id=openai/whisper-large-v3" \
  -F "language=cy"
```

**Use Your Finetuned Model:**
```bash
curl -X POST http://localhost:5511/transcribe \
  -F "soundfile=@audio.wav" \
  -F "engine=whisper" \
  -F "model_id=your-username/whisper-finetuned" \
  -F "language=cy"
```

### Python Client

```python
import requests

def transcribe(audio_path, engine=None, model_id=None, language=None):
    files = {"soundfile": open(audio_path, "rb")}
    data = {}
    if engine:
        data["engine"] = engine
    if model_id:
        data["model_id"] = model_id
    if language:
        data["language"] = language

    response = requests.post("http://localhost:5511/transcribe",
                            files=files, data=data)
    return response.json()

# Use default engine
result = transcribe("audio.wav")

# Use Whisper
result = transcribe("audio.wav",
                   engine="whisper",
                   model_id="openai/whisper-large-v3",
                   language="cy")

print(result)
# {
#   "id": "...",
#   "success": True,
#   "engine": "whisper",
#   "model": "openai/whisper-large-v3",
#   ...
# }
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/transcribe` | POST | Transcribe short audio (sync) |
| `/transcribe_long_form` | POST | Transcribe long audio (async) |
| `/get_status` | GET | Check transcription status |
| `/get_json` | GET | Download JSON output |
| `/get_srt` | GET | Download SRT subtitles |
| `/get_elan` | GET | Download ELAN file |
| `/get_text` | GET | Download plain text |
| `/get_vtt` | GET | Download WebVTT |

### API Parameters

All transcription endpoints accept:

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `soundfile` | File | Audio file (required) | `audio.wav` |
| `engine` | String | ASR engine (optional) | `vosk`, `whisper` |
| `model_id` | String | HuggingFace model ID (optional) | `openai/whisper-large-v3` |
| `language` | String | Language code (optional) | `cy`, `en`, `fr` |

## Engines

### Vosk/Kaldi (Default)
- ✅ Fast processing
- ✅ Lightweight (~1-2 GB)
- ✅ No GPU required
- ❌ Limited language support
- ❌ Lower accuracy than Whisper

### Whisper
- ✅ Excellent accuracy
- ✅ 99+ languages supported
- ✅ Supports finetuned models
- ✅ Word-level timestamps
- ❌ Slower without GPU
- ❌ Larger models (150 MB - 3 GB)

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ASR_ENGINE` | `vosk` | Default engine: `vosk` or `whisper` |
| `WHISPER_MODEL_ID` | `openai/whisper-large-v3` | Default Whisper model |
| `ASR_LANGUAGE` | `None` | Default language code |
| `REDIS_HOST` | - | Redis hostname |
| `REDIS_PORT` | - | Redis port |

### Available Whisper Models

**Official OpenAI Models:**
- `openai/whisper-base` - Fastest, lowest quality (~150 MB)
- `openai/whisper-small` - Fast, good quality (~500 MB)
- `openai/whisper-medium` - Balanced (~1.5 GB)
- `openai/whisper-large-v3` - Best quality (~3 GB)

**Custom Models:**
- Any HuggingFace Whisper model
- Your finetuned models: `username/model-name`

### GPU Support

Uncomment in `compose.yaml`:

```yaml
worker:
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
```

## How Runtime Selection Works

1. **Worker Initialization** - Both Vosk and Whisper infrastructure ready
2. **Default Engine** - Set via `ASR_ENGINE` environment variable
3. **Per-Request Override** - Pass `engine`, `model_id`, `language` parameters
4. **Model Caching** - First request loads model, subsequent requests reuse it
5. **Multiple Models** - Can cache Vosk + multiple Whisper models simultaneously

```
Request 1: engine=vosk           → Loads & caches Vosk
Request 2: engine=whisper, model_id=large-v3 → Loads & caches Whisper Large
Request 3: engine=vosk           → Reuses cached Vosk (fast!)
Request 4: engine=whisper, model_id=small → Loads & caches Whisper Small
Request 5: engine=whisper, model_id=large-v3 → Reuses cached Large (fast!)
```

## Use Cases

### Fast Draft + Quality Final
```python
# Quick draft with Vosk
draft = transcribe("interview.wav", engine="vosk")

# Final version with Whisper
final = transcribe("interview.wav",
                  engine="whisper",
                  model_id="openai/whisper-large-v3")
```

### A/B Testing
```python
vosk_result = transcribe("audio.wav", engine="vosk")
whisper_result = transcribe("audio.wav", engine="whisper")
compare_accuracy(vosk_result, whisper_result)
```

### Smart Routing
```python
if audio_is_clean:
    return transcribe(audio, engine="vosk")  # Fast
else:
    return transcribe(audio, engine="whisper")  # Accurate
```

### Multi-Model Comparison
```python
models = [
    "openai/whisper-small",
    "openai/whisper-large-v3",
    "username/custom-finetuned"
]

for model in models:
    result = transcribe(audio, engine="whisper", model_id=model)
    evaluate(result)
```

## Testing

### Run Test Suite

```bash
# Python test
python test_runtime_selection.py

# Bash test
./test_runtime_selection.sh
```

### Manual Test

```bash
# 1. Start services
docker compose up -d

# 2. Test default
curl -F "soundfile=@test.wav" http://localhost:5511/transcribe

# 3. Test Whisper
curl -F "soundfile=@test.wav" \
     -F "engine=whisper" \
     -F "model_id=openai/whisper-large-v3" \
     http://localhost:5511/transcribe

# 4. Check logs
docker compose logs -f worker
```

## Architecture

### Project Structure

```
anaouder-server/
├── api/                        # FastAPI application
│   ├── main.py                 # API endpoints with engine params
│   └── Dockerfile
├── worker/                     # Celery worker
│   ├── tasks.py                # Transcription tasks
│   ├── speech_to_text_tasks.py # Smart model caching
│   ├── transcriber_interface.py # Unified engine interface
│   ├── whisper_transcribe.py   # Whisper implementation
│   └── Dockerfile
├── compose.yaml                # Docker Compose config
├── pyproject.toml              # Dependencies
└── README.md                   # This file
```

### Data Flow

```
Client Request
    ↓
FastAPI (/transcribe)
    ↓
Celery Task (speech_to_text)
    ↓
SpeechToTextTask.get_transcriber(engine, model_id, language)
    ↓
    ├─→ VoskKaldiTranscriber → adskrivan → Vosk/Kaldi → JSON
    └─→ WhisperTranscriber → HuggingFace → Whisper → JSON
    ↓
convert_from_json (JSON → SRT, EAF, TXT, VTT)
    ↓
Return Results
```

## Performance

### Model Loading Times (First Request)
- Vosk: ~2 seconds
- Whisper Base: ~5 seconds
- Whisper Small: ~10 seconds
- Whisper Medium: ~20 seconds
- Whisper Large: ~30 seconds

### Inference Speed (Subsequent Requests)
| Model | CPU | GPU |
|-------|-----|-----|
| Vosk | Real-time or faster | - |
| Whisper Base | 2-3x real-time | Real-time |
| Whisper Small | 3-5x real-time | Real-time |
| Whisper Medium | 5-10x real-time | Real-time |
| Whisper Large | 10x+ real-time | Real-time |

### Memory Usage
- Vosk: ~1-2 GB
- Whisper Base: ~150 MB
- Whisper Small: ~500 MB
- Whisper Medium: ~1.5 GB
- Whisper Large: ~3 GB

Multiple models can be cached simultaneously.

## Troubleshooting

### Model download fails
```bash
# Pre-download manually
docker compose exec worker python -c \
  "from transformers import AutoProcessor; \
   AutoProcessor.from_pretrained('openai/whisper-large-v3')"
```

### Out of memory
- Use smaller Whisper model: `whisper-small` or `whisper-base`
- Enable GPU support
- Increase Docker memory limits

### First request very slow
- Normal - model is downloading/loading
- Subsequent requests will be fast
- Consider pre-loading models on startup

### Import errors
```bash
# Rebuild worker image
docker compose build worker
docker compose up -d
```

## Dependencies

### Core
- FastAPI - Web API
- Celery - Task queue
- Redis - Message broker
- anaouder - Vosk/Kaldi wrapper

### Whisper (Optional)
- transformers - HuggingFace library
- torch - PyTorch
- torchaudio - Audio processing
- accelerate - Faster model loading

## Development

### Install for Development

```bash
# Clone repo
git clone <repo-url>
cd anaouder-server

# Install dependencies
uv sync

# Run locally (without Docker)
# Terminal 1: Redis
redis-server

# Terminal 2: Worker
cd worker
celery -A tasks worker --loglevel=info

# Terminal 3: API
cd api
uvicorn main:app --reload
```

### Adding New Engines

To add a new ASR engine, implement `BaseTranscriber` in [worker/transcriber_interface.py](worker/transcriber_interface.py):

```python
class MyNewTranscriber(BaseTranscriber):
    @property
    def name(self) -> str:
        return "my-engine"

    def transcribe(self, audio_path: Path, output_json_path: Path):
        # Your implementation
        pass
```

Then add to the factory function:

```python
def get_transcriber(engine: str = "vosk", **kwargs):
    if engine == "my-engine":
        return MyNewTranscriber(**kwargs)
    # ... existing engines
```

## License

[Your License Here]

## Credits

- Built on anaouder (Vosk/Kaldi)
- Whisper support via HuggingFace Transformers
- OpenAI Whisper models
