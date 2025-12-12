#!/bin/bash
# Test script for runtime engine selection

API_URL="http://localhost:5511"
TEST_AUDIO="test_audio.wav"

echo "========================================="
echo "Runtime Engine Selection Test Suite"
echo "========================================="
echo ""

# Check if test audio exists
if [ ! -f "$TEST_AUDIO" ]; then
    echo "⚠️  Warning: $TEST_AUDIO not found"
    echo "   Create a test WAV file or update TEST_AUDIO variable"
    echo ""
fi

echo "Test 1: Default engine (from environment)"
echo "-------------------------------------------"
curl -X POST "$API_URL/transcribe" \
  -F "soundfile=@$TEST_AUDIO" \
  | jq '.'
echo ""
echo ""

echo "Test 2: Explicitly use Vosk"
echo "-------------------------------------------"
curl -X POST "$API_URL/transcribe" \
  -F "soundfile=@$TEST_AUDIO" \
  -F "engine=vosk" \
  | jq '.'
echo ""
echo ""

echo "Test 3: Use Whisper Large V3"
echo "-------------------------------------------"
curl -X POST "$API_URL/transcribe" \
  -F "soundfile=@$TEST_AUDIO" \
  -F "engine=whisper" \
  -F "model_id=openai/whisper-large-v3" \
  -F "language=cy" \
  | jq '.'
echo ""
echo ""

echo "Test 4: Use Whisper Small (faster)"
echo "-------------------------------------------"
curl -X POST "$API_URL/transcribe" \
  -F "soundfile=@$TEST_AUDIO" \
  -F "engine=whisper" \
  -F "model_id=openai/whisper-small" \
  -F "language=cy" \
  | jq '.'
echo ""
echo ""

echo "Test 5: Long-form with Whisper"
echo "-------------------------------------------"
RESULT=$(curl -X POST "$API_URL/transcribe_long_form" \
  -F "soundfile=@$TEST_AUDIO" \
  -F "engine=whisper" \
  -F "model_id=openai/whisper-large-v3" \
  -F "language=cy")

echo "$RESULT" | jq '.'
STT_ID=$(echo "$RESULT" | jq -r '.id')
echo ""
echo "STT ID: $STT_ID"
echo "Check status with: curl '$API_URL/get_status/?stt_id=$STT_ID'"
echo ""
echo ""

echo "========================================="
echo "All tests complete!"
echo "========================================="
