"""Offline tests for the Style Finder (no Ollama needed). Run:  uv run pytest"""

import json

import pytest
from PIL import Image

import config
from app import StyleFinderApp
from catalog_store import build_index, load_catalog
from helpers import format_alternatives_response, get_all_items_for_image, process_response
from image_processor import ImageProcessor, cosine_similarity
from llm_service import FashionLLM
from tests.conftest import FakeOllama, fake_embed


# ----------------------------- cosine_similarity -----------------------------
def test_cosine_identical_opposite_and_length_ignored():
    assert cosine_similarity([1, 2], [1, 2]) == pytest.approx(1.0)
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)
    assert cosine_similarity([1, 2], [2, 4]) == pytest.approx(1.0)   # same direction, longer


# ----------------------------- ImageProcessor -----------------------------
def test_image_to_base64_shrinks_and_is_valid_jpeg(tmp_path):
    import base64, io
    big = tmp_path / "big.png"
    Image.new("RGBA", (3000, 2000), (255, 0, 0, 128)).save(big)   # RGBA = has transparency
    b64 = ImageProcessor(FakeOllama()).image_to_base64(big)
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert img.format == "JPEG" and max(img.size) <= config.MAX_IMAGE_SIDE


def test_encode_image_returns_three_parts(tmp_path):
    f = tmp_path / "p.png"
    Image.new("RGB", (50, 50), "red").save(f)
    out = ImageProcessor(FakeOllama()).encode_image(f)
    assert out["base64"] and "red dress" in out["caption"] and len(out["vector"]) == len(fake_embed(""))


def test_encode_image_bad_file_returns_none_not_crash(tmp_path):
    out = ImageProcessor(FakeOllama()).encode_image(tmp_path / "missing.png")
    assert out == {"base64": None, "caption": None, "vector": None}


def test_find_closest_matches_ranks_best_first(collection):
    p = ImageProcessor(FakeOllama())
    matches = p.find_closest_matches(fake_embed("a red dress with black heels"), collection, k=3)
    assert [m["image"] for m, _ in matches][0] == "a.png"
    scores = [s for _, s in matches]
    assert scores == sorted(scores, reverse=True) and scores[0] > 0.85


def test_find_closest_match_single_and_error(collection):
    p = ImageProcessor(FakeOllama())
    meta, score = p.find_closest_match(fake_embed("purple hoodie"), collection)
    assert meta["image"] == "b.png"
    assert p.find_closest_match([1.0], None) == (None, None)   # broken collection -> graceful


# ----------------------------- catalog / index -----------------------------
def test_real_catalog_file_is_consistent():
    rows = load_catalog()
    assert len(rows) >= 30
    assert {r["Image"] for r in rows} == {p.name for p in config.IMAGE_DIR.glob("*.png")}
    assert all(r["Price"] > 0 and r["Link"].startswith("https://") for r in rows)


def test_build_index_uses_cache_and_one_vector_per_outfit(catalog, collection, tmp_path, monkeypatch):
    img_dir = tmp_path
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (20, 20), "red").save(img_dir / name)
    monkeypatch.setattr(config, "IMAGE_DIR", img_dir)
    fake = FakeOllama(caption="red dress")
    p = ImageProcessor(fake)
    cache = {"a.png": "cached caption for a"}               # a.png must NOT be re-captioned
    cache = build_index(p, catalog, collection, caption_cache=cache, progress=lambda m: None)
    assert collection.count() == 3                          # 3 outfits (4 items, but b/c/a de-duplicated)
    assert len(fake.chat_calls) == 2                        # only b.png and c.png hit the "LLM"
    assert cache["a.png"] == "cached caption for a" and cache["b.png"] == "red dress"


# ----------------------------- helpers -----------------------------
def test_get_all_items_for_image(catalog):
    assert [i["Item Name"] for i in get_all_items_for_image("a.png", catalog)] == ["Red dress", "Black heels"]
    assert get_all_items_for_image("zzz.png", catalog) == []


def test_process_response_cases():
    assert "No detailed analysis" in process_response("")
    out = process_response("Nice outfit.\n* one\nITEM DETAILS:\n* two")
    assert out.startswith("# Fashion Analysis") and "## Item Details" in out and "* " not in out
    refused = process_response("I cannot provide that.\nITEM DETAILS:\n- Red dress ($89.00): https://x")
    assert "Red dress" in refused and "cannot provide" not in refused


def test_format_alternatives_caps_and_fills(catalog):
    alts = [("Purple hoodie look", [catalog[2]]), ("Empty look", [])]
    out = format_alternatives_response("Base text", alts, 0.9)
    assert "Base text" in out and "[Buy it here](https://x/b1)" in out and "No items found" in out
    refused = format_alternatives_response("I cannot help", alts, 0.5)
    assert "I cannot" not in refused and "visually similar" in refused


# ----------------------------- LLM service -----------------------------
LONG = "This outfit is a formal red dress with heels. " * 5


def test_exact_vs_similar_prompt_and_header(catalog):
    items = catalog[:2]
    for score, header, wording in [(0.95, "ITEM DETAILS:", "ITEM DETAILS"), (0.5, "SIMILAR ITEMS:", "SIMILAR")]:
        fake = FakeOllama(reply=LONG + header + "\n- listed")
        FashionLLM(fake).generate_fashion_response("IMG", items, score)
        prompt = fake.chat_calls[-1][0]["content"]
        assert wording in prompt and "Red dress ($89.00): https://x/a1" in prompt   # real data is IN the prompt
        assert ("SIMILAR looks" in prompt) == (score < config.SIMILARITY_THRESHOLD)


def test_llm_safety_nets(catalog):
    items = catalog[:2]
    # 1) model forgets the item list -> we append it
    r = FashionLLM(FakeOllama(reply=LONG)).generate_fashion_response("IMG", items, 0.95)
    assert "ITEM DETAILS:" in r and "Black heels" in r
    # 2) model answers too briefly -> fallback built from real data
    r = FashionLLM(FakeOllama(reply="ok")).generate_fashion_response("IMG", items, 0.3)
    assert "SIMILAR ITEMS:" in r and "Red dress" in r
    # 3) Ollama is down -> still a usable answer, no exception
    r = FashionLLM(FakeOllama(reply=ConnectionError("down"))).generate_fashion_response("IMG", items, 0.95)
    assert "Red dress" in r


# ----------------------------- the whole pipeline -----------------------------
def make_app(catalog, collection, reply):
    fake = FakeOllama(caption="a red dress with black heels formal", reply=reply)
    return StyleFinderApp(catalog, collection, ImageProcessor(fake), FashionLLM(fake))


def test_pipeline_exact_match(catalog, collection):
    app = make_app(catalog, collection, LONG + "ITEM DETAILS:\n- Red dress ($89.00)")
    out = app.process_image(Image.new("RGB", (60, 60), "red"))
    assert "Best catalog match:** Red dress look" in out
    assert "## Item Details" in out and "More looks you may like" in out


def test_pipeline_no_image_and_ollama_down(catalog, collection):
    app = make_app(catalog, collection, LONG)
    assert "upload" in app.process_image(None).lower()
    app.processor = ImageProcessor(type("Down", (), {"chat": lambda *a, **k: 1 / 0, "embed": lambda *a, **k: 1 / 0})())
    assert "Error" in app.process_image(Image.new("RGB", (10, 10)))


def test_pipeline_empty_index(catalog):
    import chromadb
    empty = chromadb.EphemeralClient().get_or_create_collection("emptyone", configuration={"hnsw": {"space": "cosine"}})
    app = make_app(catalog, empty, LONG)
    assert "build_index" in app.process_image(Image.new("RGB", (10, 10)))


# ----------------------------- needs real Ollama (auto-skips) -----------------------------
@pytest.mark.model
def test_real_ollama_caption_and_embedding():
    import ollama
    try:
        ollama.Client(host=config.OLLAMA_HOST).list()
    except Exception:
        pytest.skip("Ollama is not running")
    p = ImageProcessor()
    out = p.encode_image(config.EXAMPLES_DIR / "test-1.png")
    assert out["caption"] and len(out["vector"]) == 768


def test_gradio_page_builds(catalog, collection):
    """The web page object can be constructed (catches typos in the UI code)."""
    from app import create_gradio_interface
    demo = create_gradio_interface(make_app(catalog, collection, LONG))
    assert demo is not None
