"""Streamlit app: check if a message is spam."""
from pathlib import Path

import joblib
import streamlit as st

from utils import clean_text

# This must be the first Streamlit command
st.set_page_config(page_title="Spam Detector", layout="centered")

# Build the path from this file's location, so it works anywhere
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_model.joblib"
MAX_CHARS = 1000

EXAMPLES = {
    "Spam example": "Congratulations! You have won a free prize. Call now to claim.",
    "Not spam example": "Are we still meeting at 5 pm tomorrow?",
    "Spam example 2": "URGENT! Txt WIN to 80062 to get your 100 cash reward today.",
    "Not spam example 2": "Can you send me the notes from class? Thanks!",
}


@st.cache_resource
def load_model():
    """Load the saved pipeline once and keep it in memory."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def set_example(text):
    """Put an example message into the text box."""
    st.session_state["message_box"] = text


def check_message(model, message):
    """Return the spam probability in percent, or None if nothing to check."""
    cleaned = clean_text(message[:MAX_CHARS])
    if cleaned == "":
        return None
    return model.predict_proba([cleaned])[0][1] * 100


def main():
    st.title("Spam Message Detector")
    st.write("Type or paste a message and click **Check message**.")

    model = load_model()
    if model is None:
        st.error("Model file not found. Run 'python train.py' first.")
        return

    # Example buttons fill the text box
    st.write("Try an example:")
    columns = st.columns(len(EXAMPLES))
    for column, (name, text) in zip(columns, EXAMPLES.items()):
        column.button(name, on_click=set_example, args=(text,),
                      use_container_width=True)

    message = st.text_area("Your message", key="message_box",
                           max_chars=MAX_CHARS, height=150)

    if st.button("Check message", type="primary"):
        if message.strip() == "":
            st.warning("Please type a message first.")
            return

        percent = check_message(model, message)
        if percent is None:
            st.warning("That message has no letters or numbers to check.")
            return

        if percent >= 50:
            st.error("SPAM: this message looks like spam.")
        else:
            st.success("NOT SPAM: this message looks safe.")
        st.metric("Spam probability", "{:.1f}%".format(percent))
        st.progress(min(int(percent), 100))

    st.caption("This model can make mistakes, especially on tricky messages.")


main()