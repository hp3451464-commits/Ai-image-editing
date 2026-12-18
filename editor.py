"""Executes an EditPlan: Pillow for text/templates, Hugging Face for photo edits."""
import os
from pathlib import Path
from statistics import median
from typing import Optional

from dotenv import load_dotenv
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps

from parser import EditPlan, Template, TextEdit

load_dotenv()
FONTS = [
    "C:/Windows/Fonts/Nirmala.ttc",
    "C:/Windows/Fonts/Nirmala.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/System/Library/Fonts/Kohinoor.ttc",
    "DejaVuSans.ttf",
]


def fit_font(text: str, width: int, height: int):
    """Largest font that fits inside width x height."""
    for path in filter(None, [os.getenv("FONT_PATH"), *FONTS]):
        try:
            font = ImageFont.truetype(path, max(height, 8) * 2)
        except OSError:
            continue
        while font.size > 8:
            left, top, right, bottom = font.getbbox(text)
            if right - left <= width and bottom - top <= height:
                break
            font = font.font_variant(size=font.size - 1)
        return font
    raise RuntimeError("Font sapadla nahi. .env madhe FONT_PATH set kara.")


def replace_text(image: Image.Image, edits: list[TextEdit]) -> Image.Image:
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for edit in edits:
        if len(edit.box_2d) != 4:
            raise ValueError("Text chi jaga sapadli nahi.")
        y0, x0, y1, x1 = (min(max(v, 0), 1000) for v in edit.box_2d)
        box = (x0 * w // 1000, y0 * h // 1000, x1 * w // 1000, y1 * h // 1000)
        bw, bh = box[2] - box[0], box[3] - box[1]
        if bw < 2 or bh < 2:
            raise ValueError("Text box chukicha aahe.")
        crop = out.crop(box)
        pix = crop.load()
        border = [pix[x, y] for x in range(bw) for y in (0, bh - 1)]
        bg = tuple(int(median(c)) for c in zip(*border))
        # Text colour = the pixels that differ most from the background
        pixels = [pix[x, y] for x in range(bw) for y in range(bh)]
        pixels.sort(key=lambda p: sum(abs(a - b) for a, b in zip(p, bg)), reverse=True)
        ink = pixels[: max(len(pixels) // 20, 1)]
        fg = tuple(int(median(c)) for c in zip(*ink))
        draw.rectangle(box, fill=bg)
        font = fit_font(edit.new_text, bw, bh)
        draw.text((box[0], box[1] + bh / 2), edit.new_text, font=font, fill=fg, anchor="lm")
    return out


def create_template(t: Template, size=(1080, 1350)) -> Image.Image:
    def colour(value, fallback):
        try:
            return ImageColor.getrgb(value)
        except ValueError:
            return fallback

    out = Image.new("RGB", size, colour(t.background, (255, 248, 231)))
    draw = ImageDraw.Draw(out)
    fg = colour(t.text_color, (40, 30, 20))
    row = min(100, 1000 // max(len(t.lines), 1))
    draw.text((540, 160), t.title, font=fit_font(t.title, 940, 120), fill=fg, anchor="mm")
    for i, line in enumerate(t.lines):
        font = fit_font(line, 900, int(row * 0.6))
        draw.text((540, 300 + i * row + row // 2), line, font=font, fill=fg, anchor="mm")
    return out


def ai_edit(image: Image.Image, prompt: str) -> Image.Image:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN .env madhe set kara.")
    import io
    from huggingface_hub import InferenceClient

    buf = io.BytesIO()
    image.convert("RGB").save(buf, "PNG")
    client = InferenceClient(token=token, timeout=180)
    return client.image_to_image(
        buf.getvalue(),
        prompt=prompt,
        model=os.getenv("HF_MODEL", "black-forest-labs/FLUX.1-Kontext-dev"),
    )


def apply_plan(plan: EditPlan, image: Optional[Image.Image] = None) -> Image.Image:
    if plan.action == "create_template" and plan.template:
        return create_template(plan.template)
    if plan.action == "unclear":
        raise ValueError(plan.message or "Command spasht kara.")
    if image is None:
        raise ValueError("Ya command sathi image upload kara.")
    image = ImageOps.exif_transpose(image)
    if not (plan.text_edits or plan.ai_prompt):
        raise ValueError("Plan apurna aahe, command punha dya.")
    if plan.text_edits:
        image = replace_text(image, plan.text_edits)
    if plan.ai_prompt:
        image = ai_edit(image, plan.ai_prompt + " Keep all existing text unchanged unless asked.")
    return image


def save(image: Image.Image, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
