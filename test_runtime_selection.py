#!/usr/bin/env python3
"""
Test script for runtime engine selection.
Demonstrates how to use the API with different engines and models.
"""

import requests
from pathlib import Path


API_URL = "http://localhost:5511"
TEST_AUDIO = "test_audio.wav"


def transcribe(audio_path, engine=None, model_id=None, language=None, long_form=False):
    """
    Transcribe audio with optional engine selection.

    Args:
        audio_path: Path to audio file
        engine: "vosk" or "whisper"
        model_id: HuggingFace model ID (Whisper only)
        language: Language code (e.g., "cy", "en")
        long_form: Use long_form endpoint (async)

    Returns:
        Response JSON
    """
    endpoint = "/transcribe_long_form" if long_form else "/transcribe"
    url = f"{API_URL}{endpoint}"

    files = {"soundfile": open(audio_path, "rb")}
    data = {}

    if engine:
        data["engine"] = engine
    if model_id:
        data["model_id"] = model_id
    if language:
        data["language"] = language

    response = requests.post(url, files=files, data=data)
    return response.json()


def get_status(stt_id):
    """Check transcription status."""
    response = requests.get(f"{API_URL}/get_status/", params={"stt_id": stt_id})
    return response.json()


def main():
    print("=" * 60)
    print("Runtime Engine Selection Test Suite")
    print("=" * 60)
    print()

    if not Path(TEST_AUDIO).exists():
        print(f"⚠️  Warning: {TEST_AUDIO} not found")
        print(f"   Create a test WAV file or update TEST_AUDIO variable")
        print()

    print("Test 1: Default engine (from environment)")
    print("-" * 60)
    result = transcribe(TEST_AUDIO)
    print(f"Engine used: {result.get('engine')}")
    print(f"Result: {result}")
    print()

    print("Test 2: Explicitly use Vosk")
    print("-" * 60)
    result = transcribe(TEST_AUDIO, engine="vosk")
    print(f"Engine used: {result.get('engine')}")
    print(f"Result: {result}")
    print()

    print("Test 3: Use Whisper Large V3")
    print("-" * 60)
    result = transcribe(
        TEST_AUDIO,
        engine="whisper",
        model_id="openai/whisper-large-v3",
        language="cy"
    )
    print(f"Engine used: {result.get('engine')}")
    print(f"Model: {result.get('model')}")
    print(f"Result: {result}")
    print()

    print("Test 4: Use Whisper Small (faster)")
    print("-" * 60)
    result = transcribe(
        TEST_AUDIO,
        engine="whisper",
        model_id="openai/whisper-small",
        language="cy"
    )
    print(f"Engine used: {result.get('engine')}")
    print(f"Model: {result.get('model')}")
    print(f"Result: {result}")
    print()

    print("Test 5: Long-form with Whisper (async)")
    print("-" * 60)
    result = transcribe(
        TEST_AUDIO,
        engine="whisper",
        model_id="openai/whisper-large-v3",
        language="cy",
        long_form=True
    )
    print(f"Result: {result}")
    if result.get("success"):
        stt_id = result.get("id")
        print(f"STT ID: {stt_id}")
        print(f"Check status with: get_status('{stt_id}')")

        # Check status
        status = get_status(stt_id)
        print(f"Status: {status}")
    print()

    print("Test 6: Compare Vosk vs Whisper")
    print("-" * 60)
    vosk_result = transcribe(TEST_AUDIO, engine="vosk")
    whisper_result = transcribe(
        TEST_AUDIO,
        engine="whisper",
        model_id="openai/whisper-large-v3",
        language="cy"
    )

    print("Vosk:")
    print(f"  Engine: {vosk_result.get('engine')}")
    print(f"  Success: {vosk_result.get('success')}")

    print("Whisper:")
    print(f"  Engine: {whisper_result.get('engine')}")
    print(f"  Model: {whisper_result.get('model')}")
    print(f"  Success: {whisper_result.get('success')}")
    print()

    print("=" * 60)
    print("All tests complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
