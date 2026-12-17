# Menu image editor

Upload a menu image, describe text edits in English, Marathi, Hindi, or
transliteration, then preview and download the edited PNG. Gemini interprets
free-form commands; the uploaded image stays local, while the command and
OCR-detected text are sent to Gemini. A limited offline parser is available
when no API key is configured.

Install dependencies and Tesseract OCR (`packages.txt` configures it for
Streamlit Community Cloud), then set the key and start the app:

```powershell
py -3 -m pip install -r requirements.txt
$env:GEMINI_API_KEY = "your-private-key"
py -3 -m streamlit run app.py
```

Keep the API key private; do not commit it to source control.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `image_editor.py`, `gemini_rules.py`, `requirements.txt`, and
   `packages.txt` to the GitHub repository.
2. In Streamlit Community Cloud, select that repository and set the app file
   path to `app.py`.
3. Add this to the app's **Secrets** settings:

   ```toml
   GEMINI_API_KEY = "your-private-key"
   ```

Keep the key out of GitHub. `app.py` is the interface, `image_editor.py`
handles OCR and image changes, and `gemini_rules.py` interprets commands.
