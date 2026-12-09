"""app.py - the WEB PAGE of the AI Nutrition Coach (FastAPI).

This file has NO AI logic. It only:
  1. shows the upload form        (GET  /)
  2. receives the photo           (POST /analyze)
  3. hands it to nutrition_coach.analyze_meal() and shows the result

Analogy: this file is the restaurant's front-of-house (takes the order, serves the plate).
nutrition_coach.py is the kitchen. Front and kitchen only talk through ONE function call.

Run:   uv run uvicorn app:app --reload        then open  http://127.0.0.1:8000
(`app:app` = "in the file app.py, the object called app")
"""

import base64
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import nutrition_coach as coach

BASE_DIR = Path(__file__).parent
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # refuse photos above 8 MB (protects memory and speed)

app = FastAPI(title="AI Nutrition Coach")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")  # style.css
templates = Jinja2Templates(directory=BASE_DIR / "templates")  # index.html lives here

# The nutrition table (a Chroma collection) is built ONCE, the first time someone needs it,
# then reused for every request. Building it costs ~60 embedding calls, so we must not
# repeat that on every click. (A "cache" is just: do the slow thing once, remember it.)
_collection = None


def get_collection():
    global _collection
    if _collection is None:
        coach.require_models()  # friendly error if Ollama / a model is missing
        _collection = coach.build_nutrition_collection(coach.make_embed_fn())
    return _collection


def render(request: Request, status_code: int = 200, **context):
    """Small helper: fill index.html with the given values and return it as a response."""
    context.setdefault("goals", coach.GOALS)
    return templates.TemplateResponse(request, "index.html", context, status_code=status_code)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Show the empty form."""
    return render(request)


@app.get("/health")
def health():
    """Tiny 'is the app alive?' check. Real deployments poll an address like this."""
    return {"status": "ok"}


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
    request: Request,
    file: UploadFile = File(...),  # the photo, from <input type="file" name="file">
    goal: str = Form("balanced"),  # from <select name="goal">
    question: str = Form("How many calories are in this food?"),  # from <input name="question">
):
    """Receive the form, run the pipeline, show the result (or a friendly error)."""
    raw = await file.read()
    if not raw:
        return render(request, status_code=400, error="Please choose a photo first.")
    if len(raw) > MAX_UPLOAD_BYTES:
        return render(request, status_code=413, error="That photo is too big (limit 8 MB).")

    try:
        report = coach.analyze_meal(raw, goal=goal, question=question.strip()[:300], collection=get_collection())
    except coach.CoachError as err:
        # Expected problems (not an image, Ollama off...) -> show the message on the page.
        return render(request, status_code=400, error=str(err))

    # Show the photo we analysed: turn its bytes into a "data URI" the <img> tag understands.
    jpeg = report.pop("image_jpeg")
    image_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()

    return render(request, report=report, image_uri=image_uri, question=question, selected_goal=goal)
