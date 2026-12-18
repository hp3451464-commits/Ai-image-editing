# AI Command-Based Image Editor

A Python app for creating simple menu images and changing image text with
natural-language commands.

## Problem statement

Changing text in an image manually can require design software and editing
skills. This app lets a user upload an image and ask for a supported change,
such as: “Change the Vada Pav price from 20 to 25.”

## Workflow

```mermaid
flowchart TD
    USER[User] -->|Image and command| APP[Streamlit app]
    APP --> PARSER[Command parser]
    PARSER --> GEMINI[Gemini understands the request]
    GEMINI --> RESPONSE[Structured response]
    RESPONSE --> VALIDATE[Pydantic validation]
    VALIDATE --> PLAN{Supported action?}
    PLAN -->|Yes| EDIT[Pillow edits text or creates a menu]
    EDIT --> RESULT[Preview and PNG download]
    PLAN -->|No or unclear| ERROR[Show an error]
```

Gemini interprets the command and identifies the text location. Pydantic
validates the resulting plan, and Pillow applies supported edits locally.

## Technologies

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| Streamlit | Web interface |
| Google Gemini | Command understanding |
| Pydantic | Edit-plan validation |
| Pillow | Image and text editing |
| `python-dotenv` | Load local environment settings |
| Hugging Face Hub | Optional image-editing helper; not connected to the app flow |

## Features

- Upload an image and enter a text-editing command.
- Preview the edited image and download it as a PNG.
- Create a basic menu template.
- Try offline image editing with a predefined plan using `demo.py`.
- Test command parsing online with `python demo.py --online`.

## Setup

### Windows PowerShell

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a local `.env` file and add your Gemini API key:

```text
GEMINI_API_KEY=your_gemini_api_key
```

### Run the app

```powershell
streamlit run app.py
```

To run the offline demo, which does not need API keys:

```powershell
python demo.py
```

Gemini command understanding requires internet access and a valid API key. The
optional Hugging Face helper uses `HF_TOKEN`, but is not currently used by
normal app commands.

## Limitations

- Text replacement works best on plain backgrounds; complex images may show
  visible patches.
- Gemini may select an imperfect text area, so review the result.
- Devanagari rendering depends on a suitable font being installed.
- The optional FLUX.1-Kontext-dev model has a non-commercial license; check its
  current terms before commercial use.
- Add authentication and usage limits before public deployment.
