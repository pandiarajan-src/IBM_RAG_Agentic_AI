"""
data/make_sample_images.py - draws the practice catalog (12 outfits) and 3 example pictures.

You do NOT need to read this file to understand the lab - it is only a "prop
department".  The original IBM lab scraped a real fashion website; scraping
is fragile and copyrighted, so we DRAW simple mannequin pictures with Pillow
instead.  The real learning is in the other files.

It writes:
    data/images/outfit-01.png ... outfit-12.png   the catalog pictures
    data/catalog.json                              one row per ITEM (name, price, link)
    examples/test-1.png, test-2.png, test-3.png    pictures to try in the app

Run it (only needed if you want to regenerate / change the catalog):
    uv run python data/make_sample_images.py
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).parent.parent
IMAGES = ROOT / "data" / "images"
EXAMPLES = ROOT / "examples"

W, H = 512, 768          # picture size in pixels
SKIN = (233, 190, 160)

# Each outfit = "what is drawn" (top/bottom/shoes/accessory) + "what the shop sells" (items).
# kind: "dress"  -> one piece;  "two" -> a top plus a bottom
OUTFITS = [
    dict(id="outfit-01", title="Red cocktail dress", style="formal evening",
         kind="dress", dress=(200, 30, 45), shoes=(20, 20, 20), accessory=None,
         items=[("Red satin cocktail dress", 89.0), ("Black pointed heels", 59.0)]),
    dict(id="outfit-02", title="Yellow tee and blue jeans", style="casual",
         kind="two", top=(250, 215, 40), top_shape="tee", bottom=(50, 90, 170), bottom_shape="pants",
         shoes=(245, 245, 245), accessory=None,
         items=[("Yellow cotton t-shirt", 19.0), ("Blue denim jeans", 49.0), ("White canvas sneakers", 45.0)]),
    dict(id="outfit-03", title="White blouse and black trousers", style="business formal",
         kind="two", top=(250, 250, 250), top_shape="blouse", bottom=(25, 25, 25), bottom_shape="pants",
         shoes=(20, 20, 20), accessory="bag",
         items=[("White silk blouse", 55.0), ("Black tailored trousers", 70.0),
                ("Black leather loafers", 80.0), ("Black leather handbag", 120.0)]),
    dict(id="outfit-04", title="Green sundress with straw hat", style="summer casual",
         kind="dress", dress=(40, 150, 80), shoes=(140, 90, 50), accessory="hat",
         items=[("Green cotton sundress", 45.0), ("Brown leather sandals", 39.0), ("Wide straw hat", 25.0)]),
    dict(id="outfit-05", title="Black top, red skirt, boots", style="edgy casual",
         kind="two", top=(20, 20, 20), top_shape="tee", bottom=(200, 30, 45), bottom_shape="skirt",
         shoes=(20, 20, 20), accessory=None,
         items=[("Black fitted top", 22.0), ("Red pleated mini skirt", 38.0), ("Black ankle boots", 95.0)]),
    dict(id="outfit-06", title="Purple hoodie and grey joggers", style="sporty athleisure",
         kind="two", top=(120, 70, 170), top_shape="hoodie", bottom=(130, 130, 135), bottom_shape="pants",
         shoes=(245, 245, 245), accessory=None,
         items=[("Purple fleece hoodie", 52.0), ("Grey jogger pants", 40.0), ("White running shoes", 85.0)]),
    dict(id="outfit-07", title="Pink top and white skirt", style="light feminine",
         kind="two", top=(245, 150, 190), top_shape="blouse", bottom=(250, 250, 250), bottom_shape="skirt",
         shoes=(245, 150, 190), accessory="hat",
         items=[("Pink ruffle blouse", 34.0), ("White A-line skirt", 36.0), ("Pink flats", 42.0), ("Pink bucket hat", 20.0)]),
    dict(id="outfit-08", title="Navy blazer and beige chinos", style="smart casual",
         kind="two", top=(25, 40, 95), top_shape="blazer", bottom=(215, 195, 160), bottom_shape="pants",
         shoes=(120, 75, 40), accessory="bag",
         items=[("Navy wool blazer", 140.0), ("Beige chino pants", 60.0),
                ("Brown leather shoes", 110.0), ("Tan messenger bag", 90.0)]),
    dict(id="outfit-09", title="Orange top, blue skirt, brown boots", style="casual autumn",
         kind="two", top=(240, 130, 30), top_shape="tee", bottom=(50, 90, 170), bottom_shape="skirt",
         shoes=(120, 75, 40), accessory=None,
         items=[("Orange knit top", 30.0), ("Blue denim skirt", 41.0), ("Brown suede boots", 99.0)]),
    dict(id="outfit-10", title="White dress and silver heels", style="bridal / formal",
         kind="dress", dress=(250, 250, 250), shoes=(190, 190, 200), accessory=None,
         items=[("White chiffon gown", 160.0), ("Silver strappy heels", 75.0)]),
    dict(id="outfit-11", title="Grey sweater, black pants, beanie", style="winter casual",
         kind="two", top=(140, 140, 145), top_shape="sweater", bottom=(25, 25, 25), bottom_shape="pants",
         shoes=(20, 20, 20), accessory="hat",
         items=[("Grey wool sweater", 58.0), ("Black slim pants", 44.0), ("Black winter boots", 90.0), ("Black knit beanie", 16.0)]),
    dict(id="outfit-12", title="Teal top and yellow skirt", style="bright casual",
         kind="two", top=(20, 150, 150), top_shape="tee", bottom=(250, 215, 40), bottom_shape="skirt",
         shoes=(245, 245, 245), accessory=None,
         items=[("Teal cotton top", 24.0), ("Yellow midi skirt", 39.0), ("White sneakers", 55.0)]),
]


def draw_outfit(spec, bg=(235, 235, 240), scale=1.0, dx=0):
    """Draw one mannequin wearing `spec`. bg/scale/dx let us make 'the same outfit, photographed differently'."""
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    cx = W // 2 + dx

    def s(v):  # scale a vertical/horizontal size around the picture centre
        return int(v * scale)

    top_y, waist_y, knee_y, foot_y = 250, 450, 600, 700
    # head + neck
    d.ellipse([cx - s(45), 90, cx + s(45), 180], fill=SKIN)
    d.rectangle([cx - s(15), 175, cx + s(15), 215], fill=SKIN)
    # accessory on the head
    if spec.get("accessory") == "hat":
        colour = spec.get("shoes")  # re-use the shoe colour so the hat matches
        if spec["id"] == "outfit-04":
            colour = (225, 195, 120)  # straw
        d.ellipse([cx - s(95), 80, cx + s(95), 120], fill=colour)
        d.ellipse([cx - s(50), 40, cx + s(50), 110], fill=colour)

    if spec["kind"] == "dress":
        d.polygon([(cx - s(70), top_y), (cx + s(70), top_y), (cx + s(150), knee_y + 40), (cx - s(150), knee_y + 40)], fill=spec["dress"])
        d.rectangle([cx - s(120), top_y, cx - s(70), top_y + 130], fill=SKIN)  # bare arms
        d.rectangle([cx + s(70), top_y, cx + s(120), top_y + 130], fill=SKIN)
        legs_y = knee_y + 40
    else:
        # top
        shape = spec["top_shape"]
        c = spec["top"]
        sleeve = {"tee": 70, "blouse": 150, "hoodie": 190, "blazer": 190, "sweater": 190}[shape]
        d.rectangle([cx - s(90), top_y, cx + s(90), waist_y], fill=c)
        d.rectangle([cx - s(140), top_y, cx - s(90), top_y + sleeve], fill=c)
        d.rectangle([cx + s(90), top_y, cx + s(140), top_y + sleeve], fill=c)
        if sleeve < 190:  # bare forearms
            d.rectangle([cx - s(140), top_y + sleeve, cx - s(95), top_y + 190], fill=SKIN)
            d.rectangle([cx + s(95), top_y + sleeve, cx + s(140), top_y + 190], fill=SKIN)
        if shape == "hoodie":
            d.ellipse([cx - s(60), 195, cx + s(60), 265], fill=c)
        if shape == "blazer":
            d.line([(cx, top_y), (cx, waist_y)], fill=(10, 15, 40), width=4)
        # bottom
        b = spec["bottom"]
        if spec["bottom_shape"] == "skirt":
            d.polygon([(cx - s(90), waist_y), (cx + s(90), waist_y), (cx + s(130), knee_y), (cx - s(130), knee_y)], fill=b)
            legs_y = knee_y
        else:
            d.rectangle([cx - s(90), waist_y, cx - s(5), foot_y - 30], fill=b)
            d.rectangle([cx + s(5), waist_y, cx + s(90), foot_y - 30], fill=b)
            legs_y = foot_y - 30
    # bare legs (only if there is a gap between hem and shoes)
    if legs_y < foot_y - 30:
        d.rectangle([cx - s(60), legs_y, cx - s(15), foot_y - 30], fill=SKIN)
        d.rectangle([cx + s(15), legs_y, cx + s(60), foot_y - 30], fill=SKIN)
    # shoes
    d.ellipse([cx - s(95), foot_y - 35, cx - s(5), foot_y + 20], fill=spec["shoes"])
    d.ellipse([cx + s(5), foot_y - 35, cx + s(95), foot_y + 20], fill=spec["shoes"])
    # handbag
    if spec.get("accessory") == "bag":
        d.rectangle([cx + s(140), 420, cx + s(215), 500], fill=(60, 40, 30))
        d.arc([cx + s(150), 385, cx + s(205), 445], 180, 360, fill=(60, 40, 30), width=6)
    return img


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    EXAMPLES.mkdir(parents=True, exist_ok=True)

    rows = []  # catalog = one row per ITEM; items of the same outfit share the same "Image" value
    for spec in OUTFITS:
        draw_outfit(spec).save(IMAGES / f"{spec['id']}.png")
        for n, (name, price) in enumerate(spec["items"], start=1):
            rows.append({
                "Image": f"{spec['id']}.png",
                "Outfit": spec["title"],
                "Style": spec["style"],
                "Item Name": name,
                "Price": price,
                "Link": f"https://shop.example.com/{spec['id']}/item-{n}",
            })
    (ROOT / "data" / "catalog.json").write_text(json.dumps(rows, indent=2))

    by_id = {o["id"]: o for o in OUTFITS}
    # test-1 and test-2: SAME outfits as the catalog, but a different background / size / position
    draw_outfit(by_id["outfit-03"], bg=(210, 225, 215), scale=0.9, dx=-20).save(EXAMPLES / "test-1.png")
    draw_outfit(by_id["outfit-06"], bg=(250, 235, 215), scale=1.05, dx=15).save(EXAMPLES / "test-2.png")
    # test-3: an outfit that is NOT in the catalog (orange dress, green boots, bag)
    new = dict(id="new", kind="dress", dress=(240, 120, 30), shoes=(30, 120, 70), accessory="bag")
    draw_outfit(new, bg=(225, 225, 245)).save(EXAMPLES / "test-3.png")
    print(f"Wrote {len(OUTFITS)} outfit images, catalog.json ({len(rows)} items) and 3 example images.")


if __name__ == "__main__":
    main()
