#!/usr/bin/env bash
# Makes two test "meeting recordings" with the Mac's built-in voice (`say`).
# Needs nothing but macOS. Usage:   bash data/make_sample_audio.sh
#
#   sample_meeting_script.txt        -> data/sample-meeting.wav        (software sprint meeting)
#   sample_earnings_call_script.txt  -> data/sample-earnings-call.wav  (finance terms like "four zero one k")
#
# Why 16 kHz mono WAV? Whisper was trained on 16 kHz audio, so we hand it
# exactly that and it has no conversion work to do.
set -euo pipefail
cd "$(dirname "$0")"                                   # work inside data/

make_wav () {                                          # make_wav <script.txt> <output.wav>
  say -v Samantha -r 170 -o tmp.aiff -f "$1"           # text -> speech
  afconvert -f WAVE -d LEI16@16000 -c 1 tmp.aiff "$2"  # aiff -> 16 kHz mono wav
  rm tmp.aiff
  echo "Created data/$2"
}

make_wav sample_meeting_script.txt        sample-meeting.wav
make_wav sample_earnings_call_script.txt  sample-earnings-call.wav
