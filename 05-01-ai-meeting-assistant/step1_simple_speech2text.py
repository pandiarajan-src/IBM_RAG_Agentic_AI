"""
STEP 1 - Speech to text with OpenAI Whisper (through Hugging Face `transformers`).
(The original lab split this into two runs: first download, then transcribe.
 Here one file does both, in two clearly marked parts.)

CONCEPT / ANALOGY
  Whisper is a *court stenographer who has listened to 680,000 hours of
  speech*. You hand over a recording, they hand back the typed words.
  "whisper-tiny.en" is the pocket-sized stenographer: ~40 MB, very fast,
  English only, a few more typos than the big models. (The final app uses
  the bigger "whisper-medium" for accuracy.)

WHAT YOU NEED
  * ffmpeg (brew install ffmpeg) - the pipeline uses it to open audio files.
  * Internet for the first run: sample audio + the Whisper model (cached afterwards).
    No internet? Make your own audio with the Mac voice:  bash data/make_sample_audio.sh

RUN
  uv run python step1_simple_speech2text.py
"""
from pathlib import Path

import requests
from transformers import pipeline

# ---------------------------------------------------------------------------
# PART A - download the sample audio file (skipped if we already have it)
# ---------------------------------------------------------------------------
URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "hTqGqoC-LrW6S79HjuJUkg/trimmed-02.wav"
)
AUDIO_PATH = Path("data/sample-meeting.wav")


def download_sample() -> bool:
    """Send a GET request for the file and save the bytes. True = we have audio."""
    if AUDIO_PATH.exists():
        return True
    try:
        response = requests.get(URL, timeout=60)
        if response.status_code == 200:                 # 200 = "OK"
            AUDIO_PATH.write_bytes(response.content)    # "wb" = write binary
            print("File downloaded successfully")
            return True
        print("Failed to download the file (status", response.status_code, ")")
    except requests.RequestException as err:            # no internet, DNS error ...
        print("Failed to download the file:", err)
    print("Create your own audio instead:  bash data/make_sample_audio.sh")
    return False


# ---------------------------------------------------------------------------
# PART B - transcribe it with Whisper
# ---------------------------------------------------------------------------
def main() -> None:
    if not download_sample():
        return

    # A `pipeline` is Hugging Face's "all-in-one box": it loads the model,
    # converts audio to numbers, runs the model and turns numbers back to text.
    pipe = pipeline(
        "automatic-speech-recognition",   # the task we want
        model="openai/whisper-tiny.en",   # which model to download and use
        # Whisper listens to 30-second windows. For longer audio we cut it into
        # 30 s chunks, transcribe each one, then glue the text together.
        chunk_length_s=30,
    )

    # batch_size = how many chunks are processed at the same time.
    prediction = pipe(str(AUDIO_PATH), batch_size=8)["text"]

    print("\n--- TRANSCRIPT ---")
    print(prediction.strip())


if __name__ == "__main__":
    main()
