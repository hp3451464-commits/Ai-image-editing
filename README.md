# AI Command-Based Image Editor

## 1. Problem statement

Manually changing text in an image can require design software and editing
skills. This project lets users upload an image and request a simple text change
in everyday language, for example: “Change the Vada Pav price from 20 to 25.”

The app uses AI to understand the request and Python image-processing tools to
make the change. It can also create a basic menu template.

## 2. Architecture and workflow

```mermaid
flowchart TD
    USER[User] -->|Image and command| UI[Streamlit app]
    UI --> PARSER[Command parser]
    PARSER -->|Command and optional image| GEMINI[Gemini API]
    GEMINI -->|Structured response| VALIDATE[Pydantic validation]
    VALIDATE --> PLAN[Edit plan]
    PLAN --> DECISION{Requested action}
    DECISION -->|Text change| PILLOW[Replace text with Pillow]
    DECISION -->|Create menu| TEMPLATE[Create template with Pillow]
    DECISION -->|Unclear| ERROR[Show an error]
    PILLOW --> RESULT[Edited image]
    TEMPLATE --> RESULT
    RESULT --> PREVIEW[Preview and PNG download]
    PREVIEW --> UI
```

1. The user enters a command and optionally uploads an image.
2. Gemini interprets the request and returns an edit plan.
3. Pydantic checks that the plan has the expected fields.
4. Pillow applies the requested text edit or creates a menu.
5. The app displays the result and offers a PNG download.

## 3. Technologies

| Technology | Purpose |
| --- | --- |
| Python | Connects the app, AI parser, and image editor. |
| Streamlit | Provides the web interface. |
| Google Gemini | Understands commands and identifies text locations. |
| Pydantic | Validates the structured edit plan. |
| Pillow | Creates templates and edits images locally. |
| `python-dotenv` | Loads API keys and settings from `.env`. |
| Hugging Face Hub | Optional image-editing helper; not connected to the app flow. |

## 4. How the main parts work

- **`app.py`:** Accepts an image and command, calls the parser and editor, then
  shows the result and download option.
- **`parser.py`:** Sends the command and optional resized image to Gemini.
  Gemini returns a plan containing the action, replacement text, and image
  coordinates.
- **`editor.py`:** Uses Pillow to create a template or replace text. For text
  replacement, it maps the plan's normalized coordinates to pixels, estimates
  the background and text colours, covers the old text, and draws the new text
  in a font size that fits.
- **`demo.py`:** Offline mode demonstrates editing with a predefined plan.
  Online mode sends sample commands to Gemini and prints the plans.

The editor works best when text is on a plain background. Complex photos,
gradients, and textures can leave visible patches. The optional Hugging Face
function exists in `editor.py`, but the parser currently disables its prompt,
so normal app commands do not use it.

## 5. Development steps

1. Defined the goal: simple menu creation and text edits from written commands.
2. Created Pydantic models for text edits, templates, and edit plans.
3. Connected Gemini to interpret commands and return structured plans.
4. Built local image operations with Pillow.
5. Connected the operations to the Streamlit interface.
6. Added offline and online demonstration modes.
7. Listed dependencies and setup instructions in the project files.

## 6. Project status

**Implemented:** Streamlit interface, Gemini command parsing, plan validation,
text replacement, menu-template creation, image preview and download, and demo
modes.

**Not yet connected or requiring further work:** Hugging Face photo editing,
improved results on complex backgrounds, broader testing, authentication, and
usage limits. Check model licensing before commercial use.

## 7. Setup

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Online command understanding requires a `GEMINI_API_KEY` in a local `.env`
file. Run `python demo.py` to try the offline example without API keys.

## Conclusion

The project turns a written command into a structured plan, then uses Pillow
to make the supported image change. The basic text-editing and menu-creation
flows are implemented. Results should be checked, and photo editing is not yet
connected to the main app.
