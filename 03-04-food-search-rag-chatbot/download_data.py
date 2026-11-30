"""
Download the real food dataset (FoodDataSet.json) into ./data/

Run it:   uv run python download_data.py

Why a Python script instead of `wget`?  wget is not installed on Windows or on many
Macs. Python's standard library can download a file on every operating system, and
uv already gave us Python, so there is nothing extra to install.

No dataset yet? Do not worry: the lab also ships `data/sample_food_data.json`
(20 foods, same layout) and falls back to it automatically.
"""

import sys
import urllib.request
from pathlib import Path

URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "sN1PIR8qp1SJ6K7syv72qQ/FoodDataSet.json"
)
TARGET = Path(__file__).parent / "data" / "FoodDataSet.json"


def main() -> int:
    TARGET.parent.mkdir(exist_ok=True)
    print(f"Downloading {URL}")
    try:
        # urlopen = "open a web address like a file"; timeout stops us waiting forever.
        with urllib.request.urlopen(URL, timeout=30) as response:
            TARGET.write_bytes(response.read())
    except Exception as error:  # network down, firewall, wrong URL ...
        print(f"Download failed: {error}")
        print("You can still continue: the lab uses data/sample_food_data.json instead.")
        return 1
    print(f"Saved to {TARGET} ({TARGET.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
