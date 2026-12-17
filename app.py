"""Streamlit entry point and user interface for the menu image editor."""

import hashlib
import io
import os

import pytesseract
import streamlit as st
from PIL import Image
from streamlit.errors import StreamlitSecretNotFoundError

from gemini_rules import GeminiInterpretationError, interpret_commands
from image_editor import (
    _font_options_for_rules,
    _interpret_commands,
    _split_commands,
    detected_text,
    edit,
    read_lines,
)

def run_app():
    st.set_page_config(page_title="Menu image editor", page_icon=":material/edit:")
    st.title("Menu image editor")
    st.caption("Upload a menu, describe the text change in your language, and get an edited preview.")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except (KeyError, StreamlitSecretNotFoundError):
            api_key = ""

    image_upload = st.file_uploader("Menu image", type=["png", "jpg", "jpeg"])
    commands_text = st.text_area(
        "What should change?",
        help="Write naturally in English, Marathi, Hindi, or transliteration. Be specific about the text and replacement.",
    )
    font_upload = st.file_uploader("Optional font override (.ttf)", type=["ttf"])
    uploaded_font = font_upload.getvalue() if font_upload else None
    font_name = font_upload.name if font_upload else None

    if api_key:
        st.caption("Gemini receives your command and OCR text only; the uploaded image stays in this app.")
    else:
        st.info(
            "For free-form commands, set GEMINI_API_KEY in the environment or Streamlit secrets. "
            "Without it, the offline parser only understands simple edit patterns."
        )

    if image_upload is None:
        st.info("Upload a menu image to begin.")
    else:
        try:
            original = Image.open(io.BytesIO(image_upload.getvalue())).convert("RGB")
        except (OSError, ValueError) as exc:
            st.error(f"Could not open this image: {exc}")
            st.stop()

        signature = hashlib.sha256(
            image_upload.getvalue()
            + b"\0"
            + commands_text.encode("utf-8")
            + b"\0"
            + (uploaded_font or b"")
        ).hexdigest()
        if api_key:
            edit_clicked = st.button("Edit image", type="primary", disabled=not commands_text.strip())
            use_gemini = True
        else:
            edit_clicked = st.button(
                "Edit simple command offline",
                type="primary",
                disabled=not commands_text.strip(),
            )
            use_gemini = False

        if edit_clicked:
            commands = _split_commands(commands_text)
            try:
                with st.spinner("Reading the menu and applying your command..."):
                    lines = read_lines(original)
                    ocr_text = detected_text(lines)
                    if use_gemini:
                        rules, unclear = interpret_commands(commands, ocr_text, api_key)
                    else:
                        rules, unclear = _interpret_commands(commands, lines)

                    edited_bytes = None
                    missed = []
                    fonts = []
                    if rules:
                        font_options = _font_options_for_rules(
                            original,
                            rules,
                            lines,
                            uploaded_font,
                            font_name,
                        )
                        font_configs = {}
                        for rule_index, choices in enumerate(font_options):
                            if choices:
                                chosen = choices[0]
                                font_configs[rule_index] = {
                                    "source": uploaded_font if uploaded_font is not None else chosen["source"],
                                    "fit": {
                                        "size": chosen["size"],
                                        "tracking": chosen["tracking"],
                                        "baseline_offset": chosen["baseline_offset"],
                                    },
                                }
                                fonts.append(chosen["label"])

                        edited, missed = edit(
                            original,
                            "\n".join(rules),
                            uploaded_font,
                            lines,
                            font_configs,
                        )
                        output = io.BytesIO()
                        edited.save(output, format="PNG")
                        edited_bytes = output.getvalue()
            except pytesseract.TesseractNotFoundError as exc:
                st.error(f"Tesseract OCR is required but was not found: {exc}")
                st.stop()
            except GeminiInterpretationError as exc:
                st.error(f"Could not interpret the command: {exc}")
                st.stop()
            except (OSError, ValueError) as exc:
                st.error(f"Could not edit this image: {exc}")
                st.stop()

            st.session_state["editor_result"] = {
                "signature": signature,
                "ocr_text": ocr_text,
                "rules": rules,
                "unclear": unclear,
                "image": edited_bytes,
                "missed": missed,
                "fonts": fonts,
            }

        result = st.session_state.get("editor_result")
        if result and result["signature"] == signature:
            with st.expander("Detected menu text"):
                st.code(result["ocr_text"] or "No text detected.")

            st.subheader("What I understood")
            if result["rules"]:
                st.code("\n".join(result["rules"]))
            for question in result["unclear"]:
                st.warning(f"Please clarify `{question['command']}`: {question['reason']}")

            for command, closest in result["missed"]:
                detail = f" Closest detected line: `{closest}`." if closest else ""
                st.warning(f"Could not apply `{command}`.{detail}")
            for font_label in result["fonts"]:
                st.caption(f"Matched font: {font_label}")

            if result["image"]:
                original_column, edited_column = st.columns(2)
                original_column.image(
                    original,
                    caption="Original",
                    alt="Original uploaded menu image",
                    width="stretch",
                )
                edited_column.image(
                    result["image"],
                    caption="Edited preview",
                    alt="Menu image with the requested text edits applied",
                    width="stretch",
                )
                st.download_button(
                    "Download edited PNG",
                    data=result["image"],
                    file_name="edited_menu.png",
                    mime="image/png",
                )
            elif not result["unclear"]:
                st.warning("No matching menu text was found, so no image changes were applied.")

if __name__ == "__main__":
    run_app()