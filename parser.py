"""Natural-language command (+ optional image) -> validated EditPlan using Gemini."""
import io
import os
from typing import Literal, Optional

from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, Field

load_dotenv()
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class TextEdit(BaseModel):
    old_text: str = Field(description="Exact text currently in the image")
    new_text: str
    box_2d: list[int] = Field(description="Tight box of old_text: ymin,xmin,ymax,xmax on 0-1000")


class Template(BaseModel):
    title: str
    lines: list[str]
    background: str = Field(description="Hex colour")
    text_color: str = Field(description="Hex colour")


class EditPlan(BaseModel):
    action: Literal["edit", "create_template", "unclear"]
    text_edits: list[TextEdit] = []
    template: Optional[Template] = None
    ai_prompt: Optional[str] = Field(None, description="English instruction for the image model")
    message: str = Field("", description="Short reply in the user's language")


SYSTEM = """You change only the TEXT inside an image. Commands may be in any language or
script, casual, with typos, and may ask for several changes. Understand the intent.
- edit: put each text or price change in text_edits. old_text and box_2d must match what is
  visible; for a blank price such as a currency sign with dashes, box the whole blank and
  keep the currency sign in new_text. Write new_text in the language and script the user
  asks for, otherwise match the image. Never set ai_prompt.
- unclear: the target is missing or ambiguous, or the request is not a text change
  (background, objects, colours). Explain briefly in message, in the user's language.
Never invent prices or text."""


def parse_command(command: str, image: Optional[Image.Image] = None) -> EditPlan:
    if not command.strip():
        raise ValueError("Command rikami aahe.")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY .env madhe set kara.")
    from google import genai
    from google.genai import errors, types

    contents = [command]
    if image is not None:
        buf = io.BytesIO()
        small = image.convert("RGB")
        small.thumbnail((1600, 1600))
        small.save(buf, "JPEG", quality=85)
        contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
    client = genai.Client(api_key=key)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        response_schema=EditPlan,
    )
    # Busy (503) or rate-limited (429): move to the next model
    models = dict.fromkeys(
        [os.getenv("GEMINI_MODEL") or DEFAULT_MODEL, DEFAULT_MODEL, "gemini-3.6-flash", "gemini-3.8-flash"]
    )
    error = None
    for model in models:
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            plan = EditPlan.model_validate_json(response.text)
            plan.ai_prompt = None  # text-only app: never call the photo model
            if plan.action == "edit" and not plan.text_edits:
                plan.action, plan.message = "unclear", "Fakt text badal karta yeto. Konta text badlaycha te liha."
            return plan
        except errors.APIError as exc:
            if exc.code not in (404, 429, 500, 503):
                raise
            error = exc
    raise RuntimeError(f"Gemini sadhya uplabdha nahi, thodya velane try kara. ({error.code})")