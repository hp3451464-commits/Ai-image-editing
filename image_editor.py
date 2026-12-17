"""OCR, text matching, font fitting, and menu image editing."""

import difflib
import io
from pathlib import Path
import re

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont

def clean(text):
    return re.sub(r"[^\w]", "", text).casefold()


def _number_tokens(text):
    normalized = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.findall(r"\d+", normalized)


def _similarity(left, right):
    return difflib.SequenceMatcher(None, clean(left), clean(right), autojunk=False).ratio()


def _ocr_lines_for_variant(processed, scale, image_size, psm):
    data = pytesseract.image_to_data(
        processed,
        config=f"--oem 3 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    grouped = {}
    confidences = []
    image_width, image_height = image_size

    for index, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < 0:
            continue

        x = max(0, round(int(data["left"][index]) / scale))
        y = max(0, round(int(data["top"][index]) / scale))
        right = min(image_width, round((int(data["left"][index]) + int(data["width"][index])) / scale))
        bottom = min(image_height, round((int(data["top"][index]) + int(data["height"][index])) / scale))
        if right <= x or bottom <= y:
            continue

        key = (
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index],
        )
        grouped.setdefault(key, []).append((x, y, right - x, bottom - y, text))
        confidences.append(confidence)

    lines = [sorted(words, key=lambda word: word[0]) for words in grouped.values()]
    lines.sort(key=lambda line: min(word[1] for word in line))
    average_confidence = sum(confidences) / len(confidences) if confidences else 0
    score = average_confidence + min(len(confidences), 30) * 0.5
    return lines, score


def read_lines(img):
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = 2
    enlarged = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(enlarged)
    _, threshold = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants = (enhanced, threshold, cv2.bitwise_not(threshold))

    candidates = [
        _ocr_lines_for_variant(variant, scale, img.size, psm)
        for variant in variants
        for psm in (6, 11)
    ]
    return max(candidates, key=lambda candidate: candidate[1])[0]


def detected_text(lines):
    return "\n".join(" ".join(word[4] for word in line) for line in lines)


def draw_ocr_boxes(img, lines):
    annotated = img.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width = max(1, round(min(img.size) / 500))
    for line in lines:
        for x, y, word_width, word_height, _ in line:
            draw.rectangle(
                (x, y, x + word_width, y + word_height),
                outline=(255, 40, 40),
                width=width,
            )
    return annotated


def _best_span(target, words, exact_numbers=False):
    target_word_count = max(1, len(target.split()))
    min_words = max(1, target_word_count - 1)
    max_words = min(len(words), target_word_count + 2)
    best = None

    for start in range(len(words)):
        for end in range(start + min_words, min(len(words), start + max_words) + 1):
            span = words[start:end]
            candidate = " ".join(word[4] for word in span)
            if exact_numbers and _number_tokens(candidate) != _number_tokens(target):
                continue
            score = _similarity(target, candidate)
            if best is None or score > best[0]:
                best = (score, span, candidate)
    return best


def _match_threshold(text):
    length = len(clean(text))
    if length <= 3:
        return 0.66
    if length <= 6:
        return 0.82
    return 0.76


def find(lines, item, old):
    old_numbers = _number_tokens(old)
    best_match = None

    for line in lines:
        item_match = _best_span(item, line, exact_numbers=True) if item else None
        item_score = item_match[0] if item_match else 1.0
        if item and item_score < _match_threshold(item):
            continue

        old_match = _best_span(old, line, exact_numbers=True)
        if old_match is None:
            continue
        old_score, words, candidate = old_match
        if old_numbers and _number_tokens(candidate) != old_numbers:
            continue
        if old_score < _match_threshold(old):
            continue

        score = old_score + item_score
        if best_match is None or score > best_match[0]:
            best_match = (score, words)

    if best_match is None:
        return None

    words = best_match[1]
    if old_numbers:
        line = next(line for line in lines if all(word in line for word in words))
        first_index = line.index(words[0])
        if first_index > 0 and "₹" in line[first_index - 1][4]:
            words = line[first_index - 1 : first_index] + words
    return words


def closest_line(lines, item, old):
    best = None
    for line in lines:
        line_text = " ".join(word[4] for word in line)
        old_match = _best_span(old, line)
        old_score = old_match[0] if old_match else 0.0
        item_match = _best_span(item, line) if item else None
        item_score = item_match[0] if item_match else 1.0
        score = (old_score + item_score) / 2
        if best is None or score > best[0]:
            best = (score, line_text)
    return best[1] if best else None


_WORD_ALIASES = {
    "change": ("change", "changes", "changed", "changing", "badal", "badlo", "kar", "karo", "kara"),
    "price": ("price", "prices", "rate", "daam", "kimat", "keemat"),
    "currency": ("rupee", "rupees", "rupess", "rupya", "rupaye", "rs", "inr"),
    "as": ("as",),
    "to": ("to", "into"),
}
_COMMAND_NOISE = {
    "a", "an", "and", "at", "cha", "che", "chi", "chya", "for", "from",
    "item", "line", "name", "new", "of", "old", "on", "please", "the",
}


def _command_tokens(command):
    return re.findall(r"₹|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[^\W\d_]+", command, flags=re.UNICODE)


def _canonical_word(token):
    token = token.casefold()
    for canonical, aliases in _WORD_ALIASES.items():
        if token in aliases:
            return canonical

    best_alias = None
    best_score = 0.0
    for canonical, aliases in _WORD_ALIASES.items():
        for alias in aliases:
            if token[:1] != alias[:1]:
                continue
            score = difflib.SequenceMatcher(None, token, alias, autojunk=False).ratio()
            if score > best_score:
                best_alias = canonical
                best_score = score

    threshold = 0.9 if len(token) < 4 else 0.78 if len(token) < 5 else 0.72
    return best_alias if best_score >= threshold else token


def _item_name(tokens):
    ignored = {"change", "price", "currency", "as", "to"}
    words = [
        token for token in tokens
        if token != "₹"
        and not _number_tokens(token)
        and _canonical_word(token) not in ignored
        and token.casefold() not in _COMMAND_NOISE
    ]
    return " ".join(word.title() for word in words)


def _price_from_ocr(item, lines):
    matches = []
    for line in lines:
        item_match = _best_span(item, line, exact_numbers=True)
        if item_match and item_match[0] >= _match_threshold(item):
            matches.append((item_match[0], line))

    if not matches:
        return None, "I couldn't find a clear OCR line for this item. Please include its current price."

    best_score = max(score for score, _ in matches)
    best_lines = [line for score, line in matches if best_score - score <= 0.03]
    unique_lines = {tuple(line) for line in best_lines}
    if len(unique_lines) != 1:
        return None, "More than one menu line could match this item. Please include the current price explicitly."

    line = list(next(iter(unique_lines)))
    prices = _number_tokens(" ".join(word[4] for word in line))
    if len(prices) != 1:
        return None, "I couldn't identify exactly one current price on this item line. Please include it explicitly."
    return prices[0], None


def _interpret_command(command, lines):
    command = command.strip()
    if not command:
        return None, "The command is empty."

    if "=" in command:
        left, new = command.split("=", 1)
        if ":" in left:
            item, old = left.split(":", 1)
            item, old, new = item.strip(), old.strip(), new.strip()
            if item and old and new:
                return f"{item} : {old} = {new}", None
        else:
            old, new = left.strip(), new.strip()
            if old and new:
                return f"{old} = {new}", None
        return None, "The existing rule needs text on both sides of `=`."

    tokens = _command_tokens(command)
    canonical = [_canonical_word(token) for token in tokens]
    price_index = next((i for i, word in enumerate(canonical) if word == "price"), None)

    if price_index is not None:
        prefix_item = _item_name(tokens[:price_index])
        suffix_end = next(
            (
                i for i in range(price_index + 1, len(tokens))
                if canonical[i] == "to" or _number_tokens(tokens[i])
            ),
            len(tokens),
        )
        suffix_item = _item_name(tokens[price_index + 1 : suffix_end])
        item = prefix_item or suffix_item
        if not item:
            return None, "I couldn't identify which menu item you mean."

        amount_positions = [(i, token) for i, token in enumerate(tokens) if _number_tokens(token)]
        if len(amount_positions) == 2:
            (old_index, old), (new_index, new) = amount_positions
            if not any(canonical[i] == "to" for i in range(old_index + 1, new_index)):
                return None, "Please state the price change as `old price to new price`."
            return f"{item} : {old} = {new}", None
        if len(amount_positions) == 1:
            new = amount_positions[0][1]
            old, error = _price_from_ocr(item, lines)
            if error:
                return None, error
            return f"{item} : {old} = {new}", None
        return None, "Please specify the new price, and the old price too if it is not clear on the OCR line."

    separators = [i for i, word in enumerate(canonical) if word in {"as", "to"}]
    if separators:
        separator = separators[-1]
        old = _item_name(tokens[:separator])
        new = _item_name(tokens[separator + 1 :])
        if old and new:
            return f"{old} = {new}", None
        return None, "I couldn't tell which text should be replaced and what it should become."

    return None, "I couldn't identify a rename or price-change pattern. Please clarify using `old = new` or `item : old price = new price`."


def _split_commands(text):
    return [
        command.strip()
        for command in re.split(r"\r?\n|,\s*(?!\d)", text)
        if command.strip()
    ]


def _interpret_commands(commands, lines):
    rules = []
    unclear = []
    for index, command in enumerate(commands):
        rule, error = _interpret_command(command, lines)
        if rule:
            rules.append(rule)
        else:
            unclear.append({"index": index, "command": command, "reason": error})

    # Apply price edits before renames so both can target the original OCR line.
    rules.sort(key=lambda rule: 0 if " : " in rule.split("=", 1)[0] else 1)
    return rules, unclear


def _estimate_background_color(arr, box):
    x1, y1, x2, y2 = box
    pad = max(2, min(6, round((y2 - y1) * 0.15)))
    outer_x1, outer_y1 = max(0, x1 - pad), max(0, y1 - pad)
    outer_x2, outer_y2 = min(arr.shape[1], x2 + pad), min(arr.shape[0], y2 + pad)
    region = arr[outer_y1:outer_y2, outer_x1:outer_x2]
    background_mask = np.ones(region.shape[:2], dtype=bool)
    background_mask[y1 - outer_y1 : y2 - outer_y1, x1 - outer_x1 : x2 - outer_x1] = False
    background = region[background_mask]
    if background.size == 0:
        return np.median(arr.reshape(-1, 3), axis=0)
    return np.median(background, axis=0)


def _estimate_text_color(arr, box):
    x1, y1, x2, y2 = box
    background_color = _estimate_background_color(arr, box)
    crop = arr[y1:y2, x1:x2]

    if crop.size == 0:
        return (0, 0, 0)

    differences = np.linalg.norm(crop.astype(float) - background_color, axis=2)
    cutoff = max(18, float(np.percentile(differences, 75)))
    foreground = crop[differences >= cutoff]
    if foreground.size == 0:
        foreground = crop.reshape(-1, 3)[np.argmax(differences)]
        return tuple(int(channel) for channel in foreground)
    color = np.median(foreground, axis=0)
    return tuple(int(channel) for channel in color)


def _source_glyph_mask(img, box):
    arr = np.asarray(img.convert("RGB"))
    x1, y1, x2, y2 = box
    crop = arr[y1:y2, x1:x2]
    background = _estimate_background_color(arr, box)
    text_color = _estimate_text_color(arr, box)
    background_distance = np.linalg.norm(crop.astype(float) - background, axis=2)
    text_distance = np.linalg.norm(crop.astype(float) - np.asarray(text_color), axis=2)
    mask = (text_distance <= background_distance + 2) & (background_distance > 12)

    if not mask.any():
        cutoff = max(18, float(np.percentile(background_distance, 65)))
        mask = background_distance >= cutoff

    positions = np.argwhere(mask)
    if positions.size == 0:
        return None, None
    top, left = positions.min(axis=0)
    bottom, right = positions.max(axis=0) + 1
    return mask[top:bottom, left:right], (int(left), int(top))


def _render_font_mask(font, text, tracking: float = 0.0):
    bounds = font.getbbox(text or "Ag", anchor="ls")
    text_width = _text_advance(font, text or "Ag", tracking)
    pad = 6
    glyph_left = min(0, bounds[0])
    glyph_right = max(bounds[2], int(np.ceil(text_width)))
    width = max(1, glyph_right - glyph_left + pad * 2)
    height = max(1, bounds[3] - bounds[1] + pad * 2)
    baseline = pad - bounds[1]
    origin_x = pad - glyph_left
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)

    if not tracking:
        draw.text((origin_x, baseline), text, font=font, fill=255, anchor="ls")
    else:
        x = origin_x
        for character in text:
            draw.text((x, baseline), character, font=font, fill=255, anchor="ls")
            x += font.getlength(character) + tracking

    mask = np.asarray(image) > 80
    positions = np.argwhere(mask)
    if positions.size == 0:
        return None, None
    top, left = positions.min(axis=0)
    bottom, right = positions.max(axis=0) + 1
    return mask[top:bottom, left:right], int(baseline - top)


def _text_advance(font, text, tracking):
    if not tracking:
        return font.getlength(text)
    return sum(font.getlength(character) for character in text) + tracking * max(0, len(text) - 1)


def _shape_similarity(target, candidate):
    target_height, target_width = target.shape
    candidate_height, candidate_width = candidate.shape
    x_offsets = {0, target_width - candidate_width, (target_width - candidate_width) // 2}
    y_offsets = {0, target_height - candidate_height, (target_height - candidate_height) // 2}
    best = 0.0

    for x_offset in x_offsets:
        for y_offset in y_offsets:
            left = min(0, x_offset)
            top = min(0, y_offset)
            right = max(target_width, x_offset + candidate_width)
            bottom = max(target_height, y_offset + candidate_height)
            target_canvas = np.zeros((bottom - top, right - left), dtype=bool)
            candidate_canvas = np.zeros_like(target_canvas)
            target_canvas[-top : -top + target_height, -left : -left + target_width] = target
            candidate_canvas[
                y_offset - top : y_offset - top + candidate_height,
                x_offset - left : x_offset - left + candidate_width,
            ] = candidate
            union = np.count_nonzero(target_canvas | candidate_canvas)
            if union:
                score = np.count_nonzero(target_canvas & candidate_canvas) / union
                best = max(best, score)
    return best


def _font_files():
    roots = (
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/usr/lib/fonts"),
        Path(__file__).resolve().parent / "fonts",
    )
    paths = {}
    for root in roots:
        if root.is_dir():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.casefold() in {".ttf", ".otf"}:
                    paths[str(path.resolve())] = path
    return sorted(paths.values(), key=lambda path: path.name.casefold())


def _font_label(font, source, uploaded_name=None):
    family, style = font.getname()
    if uploaded_name:
        return f"Uploaded: {uploaded_name} ({family} {style})"
    path = Path(source)
    location = "\\".join(path.parts[-3:])
    return f"{family} {style} ({location})"


def _rank_fonts(
    img,
    words,
    uploaded_font=None,
    uploaded_name=None,
    replacement_text=None,
    limit=5,
):
    box = (
        min(word[0] for word in words),
        min(word[1] for word in words),
        max(word[0] + word[2] for word in words),
        max(word[1] + word[3] for word in words),
    )
    target, target_offset = _source_glyph_mask(img, box)
    if target is None or target_offset is None:
        return []

    reference = " ".join(word[4] for word in words)
    sources = (
        [(uploaded_font, uploaded_name)]
        if uploaded_font is not None
        else [(str(path), None) for path in _font_files()]
    )
    ranked = []

    for source, name in sources:
        try:
            reference_font = _load_font(100, source)
            reference_mask, _ = _render_font_mask(reference_font, reference)
            if reference_mask is None:
                continue

            base_size = max(6, round(100 * target.shape[0] / reference_mask.shape[0]))
            best = None
            for size in sorted({max(6, base_size - 1), base_size, base_size + 1}):
                font = _load_font(size, source)
                for tracking in (0.0, -0.5, 0.5, -1.0, 1.0):
                    rendered, baseline_in_glyph = _render_font_mask(font, reference, tracking)
                    if rendered is None or baseline_in_glyph is None:
                        continue
                    score = _shape_similarity(target, rendered)
                    if best is None or score > best["score"]:
                        best = {
                            "score": score,
                            "size": size,
                            "tracking": tracking,
                            "baseline_offset": target_offset[1] + baseline_in_glyph,
                            "source": source,
                            "label": _font_label(font, source, name),
                        }
            if best and replacement_text:
                _load_font(best["size"], source).getbbox(replacement_text, anchor="ls")
        except OSError as exc:
            if uploaded_font is not None:
                raise ValueError(
                    f"The uploaded font cannot render the detected text "
                    f"{reference!r} or replacement {replacement_text!r}."
                ) from exc
            continue

        if best:
            ranked.append(best)

    return sorted(ranked, key=lambda font: font["score"], reverse=True)[:limit]


def _alignment_for_words(img, lines, words, old):
    if _number_tokens(old):
        return "right"
    line = next((line for line in lines if all(word in line for word in words)), words)
    line_left = min(word[0] for word in line)
    line_right = max(word[0] + word[2] for word in line)
    line_center = (line_left + line_right) / 2
    if abs(line_center - img.width / 2) <= img.width * 0.04:
        return "center"
    words_left = min(word[0] for word in words)
    if words_left > line_left + (line_right - line_left) * 0.65:
        return "right"
    return "left"


def _font_options_for_rules(img, rules, lines, uploaded_font=None, uploaded_name=None):
    options = []
    for rule in rules:
        left, replacement = rule.split("=", 1)
        item, old = left.split(":", 1) if ":" in left else ("", left)
        words = find(lines, item.strip(), old.strip())
        options.append(
            _rank_fonts(
                img,
                words,
                uploaded_font,
                uploaded_name,
                replacement.strip(),
            )
            if words
            else []
        )
    return options


def _load_font(size, font_source):
    if font_source is not None:
        if isinstance(font_source, bytes):
            font_source = io.BytesIO(font_source)
        if hasattr(font_source, "seek"):
            font_source.seek(0)
        return ImageFont.truetype(font_source, size)

    for path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_tracked_text(draw, position, text, font, fill, tracking):
    x, baseline = position
    if not tracking:
        draw.text((x, baseline), text, font=font, fill=fill, anchor="ls")
        return
    for character in text:
        draw.text((x, baseline), character, font=font, fill=fill, anchor="ls")
        x += font.getlength(character) + tracking


def replace(img, words, new, font_source=None, fit=None, alignment="left"):
    x1 = min(word[0] for word in words)
    y1 = min(word[1] for word in words)
    x2 = max(word[0] + word[2] for word in words)
    y2 = max(word[1] + word[3] for word in words)
    arr = np.asarray(img.convert("RGB")).copy()
    text_color = _estimate_text_color(arr, (x1, y1, x2, y2))

    pad = max(2, round((y2 - y1) * 0.08))
    mask = np.zeros(arr.shape[:2], dtype=np.uint8)
    mask[
        max(y1 - pad, 0) : min(y2 + pad, arr.shape[0]),
        max(x1 - pad, 0) : min(x2 + pad, arr.shape[1]),
    ] = 255
    cleaned = Image.fromarray(cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA))

    reference = " ".join(word[4] for word in words)
    if "₹" in reference and "₹" not in new:
        new = "₹" + new

    box_height = max(1, y2 - y1)
    reference_font = _load_font(100, font_source)
    try:
        _, ref_top, _, ref_bottom = reference_font.getbbox(reference or "Ag")
    except OSError:
        _, ref_top, _, ref_bottom = reference_font.getbbox("Ag")
    font_size = fit["size"] if fit else max(8, round(100 * box_height / max(1, ref_bottom - ref_top)))
    tracking = fit["tracking"] if fit else 0.0
    if fit:
        baseline_offset = fit["baseline_offset"]
    else:
        try:
            baseline_offset = max(
                1,
                -_load_font(font_size, font_source).getbbox(reference or "Ag", anchor="ls")[1],
            )
        except OSError:
            baseline_offset = max(1, -_load_font(font_size, font_source).getbbox("Ag", anchor="ls")[1])
    font = _load_font(font_size, font_source)
    draw = ImageDraw.Draw(cleaned)
    box_width = max(1, x2 - x1)
    text_width = _text_advance(font, new, tracking)
    if text_width > box_width and font_size > 8:
        scale = box_width / text_width
        font_size = max(8, round(font_size * scale))
        tracking *= scale
        baseline_offset = max(1, round(baseline_offset * scale))
        font = _load_font(font_size, font_source)

    text_width = _text_advance(font, new, tracking)
    if alignment == "right":
        x = x2 - text_width
    elif alignment == "center":
        x = (x1 + x2 - text_width) / 2
    else:
        x = x1
    _draw_tracked_text(draw, (x, y1 + baseline_offset), new, font, text_color, tracking)
    return cleaned


def edit(img, commands, font_source=None, lines=None, font_configs=None):
    lines = read_lines(img) if lines is None else lines
    font_configs = font_configs or {}
    missed = []
    out = img.convert("RGB")

    for command_index, command in enumerate(filter(str.strip, commands.splitlines())):
        try:
            left, new = command.split("=", 1)
            item, old = left.split(":", 1) if ":" in left else ("", left)
            item, old, new = item.strip(), old.strip(), new.strip()
            if not old or not new:
                raise ValueError
        except ValueError:
            missed.append((command, None))
            continue

        words = find(lines, item, old)
        if words:
            config = font_configs.get(command_index, {})
            selected_source = config.get("source", font_source)
            out = replace(
                out,
                words,
                new,
                selected_source,
                config.get("fit"),
                _alignment_for_words(img, lines, words, old),
            )
        else:
            missed.append((command, closest_line(lines, item, old)))

    return out, missed





