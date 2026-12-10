"""
data/generate_images_mflux.py - generate photorealistic catalog pictures with mflux-generate.

Reads the OUTFITS list from make_sample_images.py (parsed with `ast`, so Pillow
is NOT needed and the other file is never executed), then runs `mflux-generate`
once per outfit, one at a time (each run finishes before the next starts).

Output: data/generated/output-0001.png, output-0002.png, ...

Usage:
    python3 data/generate_images_mflux.py             # generate all
    python3 data/generate_images_mflux.py --dry-run   # only print the commands
    python3 data/generate_images_mflux.py --skip-existing
"""

import argparse
import ast
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = HERE / "make_sample_images.py"
# NOT data/images: tests/test_core.py requires that folder to hold exactly the catalog pictures.
OUT_DIR = HERE / "generated"

PROMPT = (
    "a north indian white girl wearing a {title} in {style}{accessory} along with {items}, "
    "she is in textile showroom with good lighting condition, no others in the image, "
    "background should be blur but herself and her cloths are good visible for a "
    "clothing advertisement, photorealistic"
)


def load_outfits():
    """Find `OUTFITS = [dict(...), ...]` in the source and return plain dicts."""
    tree = ast.parse(SOURCE.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "OUTFITS" for t in node.targets
        ):
            assert isinstance(node.value, ast.List)
            return [
                {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
                for call in node.value.elts
                if isinstance(call, ast.Call)
            ]
    sys.exit(f"OUTFITS not found in {SOURCE}")


def join_items(names):
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def build_prompt(outfit):
    acc = outfit.get("accessory")
    return PROMPT.format(
        title=outfit["title"],
        style=outfit["style"],
        accessory=f" with a {acc}" if acc else "",  # no accessory -> phrase is dropped
        items=join_items([item[0] for item in outfit["items"]]),  # text only, no prices
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print commands, do not run")
    ap.add_argument("--skip-existing", action="store_true", help="skip files that already exist")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outfits = load_outfits()

    for n, outfit in enumerate(outfits, start=1):
        out = OUT_DIR / f"output-{n:04d}.png"
        cmd = [
            "mflux-generate", "--model", "schnell",
            "--prompt", build_prompt(outfit),
            "--steps", "4", "--seed", "42",
            "--width", "512", "--height", "768",
            "-q", "4", "--output", str(out),
        ]
        print(f"[{n}/{len(outfits)}] {out.name}: {outfit['title']}", flush=True)
        if args.dry_run:
            print("   ", " ".join(repr(c) if " " in c else c for c in cmd))
            continue
        if args.skip_existing and out.exists():
            print("    exists, skipping")
            continue
        # subprocess.run blocks until mflux-generate exits -> only one runs at a time
        result = subprocess.run(cmd)
        if result.returncode != 0:
            sys.exit(f"mflux-generate failed on {out.name} (exit {result.returncode}); stopping.")

    print("Done.")


if __name__ == "__main__":
    main()
