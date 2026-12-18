import io

import streamlit as st
from PIL import Image

from editor import apply_plan
from parser import parse_command

st.set_page_config(page_title="AI Command-Based Image Editor")
st.title("AI Command-Based Image Editor")
st.caption("Image ani command Gemini la jatat; photo edit sathi Hugging Face la.")

upload = st.file_uploader("Image (template sathi garaj nahi)", type=["png", "jpg", "jpeg", "webp"])
command = st.text_input("Command", placeholder="Vada Pav chi price 20 chya jagi 25 kar")
# Keep the latest result so the next command edits it
file_id = upload.file_id if upload else None
if "image" not in st.session_state or st.session_state.get("file_id") != file_id:
    st.session_state.file_id = file_id
    st.session_state.image = Image.open(upload) if upload else None
image = st.session_state.image
if image:
    st.image(image, caption="Sadhyachi image")

if st.button("Edit kara", type="primary"):
    try:
        with st.spinner("Kaam chalu aahe..."):
            plan = parse_command(command, image)
            result = apply_plan(plan, image)
        st.session_state.image = result
        st.image(result, caption=plan.message or "Result")
        buf = io.BytesIO()
        result.save(buf, "PNG")
        st.download_button("Download PNG", buf.getvalue(), "edited.png", "image/png")
        with st.expander("JSON plan"):
            st.json(plan.model_dump())
    except Exception as exc:  # show API/quota errors to the user
        st.error(str(exc))
