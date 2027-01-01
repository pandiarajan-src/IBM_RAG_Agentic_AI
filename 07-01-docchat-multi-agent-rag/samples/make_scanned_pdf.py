"""Re-creates scanned_memo.pdf, an image-only PDF used in Step 1.

    uv run python samples/make_scanned_pdf.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

page = Image.new("RGB", (1240, 1754), "white")      # A4 at 150 dpi
draw = ImageDraw.Draw(page)
big, normal = ImageFont.load_default(size=52), ImageFont.load_default(size=34)

draw.text((100, 120), "Office Memo: Server Room Rules", font=big, fill="black")
for n, line in enumerate([
    "This page is a picture of text, like a scanned paper document.",
    "The server room temperature must stay below 27 degrees Celsius.",
    "Visitors need a badge and must sign the log book.",
    "The backup generator is tested on the first Monday of each month.",
    "For emergencies call extension 4417.",
]):
    draw.text((100, 260 + n * 70), line, font=normal, fill="black")

page.save(Path(__file__).with_name("scanned_memo.pdf"), resolution=150)
print("Wrote scanned_memo.pdf")
