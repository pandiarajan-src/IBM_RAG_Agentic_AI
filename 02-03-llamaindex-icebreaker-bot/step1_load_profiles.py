"""Step 1 - Load profiles and cut them into Documents. No AI, no network.

    uv run python step1_load_profiles.py
"""
from icebreaker.profiles import load_profile_dir

for docs in load_profile_dir("sample_profiles"):
    print(f"\n=== {docs[0].metadata['person']}: {len(docs)} Documents ===")
    for d in docs:
        print(f"--- section: {d.metadata['section']}")
        print(d.text[:200])
