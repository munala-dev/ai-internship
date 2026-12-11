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

# Real results from outputs/evaluation_report.txt (update if you retrain)
STATS = [
    ("98.5%", "Accuracy"),
    ("99.1%", "Spam precision"),
    ("88.9%", "Spam recall"),
    ("1,026", "Test messages"),
]

EXAMPLES = {
    "Spam 1": "Congratulations! You have won a free prize. Call now to claim.",
    "Spam 2": "URGENT! Txt WIN to 80062 to get your 100 cash reward today.",
    "Not spam 1": "Are we still meeting at 5 pm tomorrow?",
    "Not spam 2": "Can you send me the notes from class? Thanks!",
}

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 820px; padding-top: 2rem; padding-bottom: 3rem;}

.hero {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 60%, #3b82f6 100%);
    border-radius: 16px;
    padding: 2.4rem 2rem;
    text-align: center;
    margin-bottom: 1.2rem;
}
.hero h1 {
    color: #ffffff; font-size: 2.3rem; font-weight: 800;
    margin: 0 0 0.5rem 0; padding: 0; letter-spacing: -0.5px;
}
.hero p {
    color: #dbeafe; font-size: 1.05rem; margin: 0 auto; max-width: 560px;
}

.stats {
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 0.8rem; margin-bottom: 1.8rem;
}
.stat {
    background: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 12px; padding: 0.9rem 0.5rem; text-align: center;
}
.stat .value {font-size: 1.5rem; font-weight: 800; color: #2563eb;}
.stat .label {font-size: 0.8rem; opacity: 0.75; font-weight: 600;}

.section-title {
    font-size: 1.35rem; font-weight: 800; margin: 1.6rem 0 0.2rem 0;
}
.section-sub {opacity: 0.75; margin-bottom: 0.8rem;}

.stButton > button {border-radius: 10px; font-weight: 600;}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #2563eb; border-color: #2563eb; color: #ffffff;
}
.stTextArea textarea {border-radius: 10px;}

.footer {
    text-align: center; opacity: 0.65; font-size: 0.85rem;
    margin-top: 2.5rem; padding-top: 1rem;
    border-top: 1px solid rgba(128, 128, 128, 0.25);
}

@media (max-width: 640px) {
    .stats {grid-template-columns: repeat(2, 1fr);}
    .hero h1 {font-size: 1.8rem;}
}
</style>
"""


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


def show_hero():
    """Top banner with the title and a one-line description."""
    st.markdown(
        '<div class="hero">'
        "<h1>Spam Message Detector</h1>"
        "<p>Paste any SMS or email text and a machine learning model "
        "tells you if it looks like spam, with a probability score.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    cards = "".join(
        f'<div class="stat"><div class="value">{value}</div>'
        f'<div class="label">{label}</div></div>'
        for value, label in STATS
    )
    st.markdown(f'<div class="stats">{cards}</div>', unsafe_allow_html=True)


def show_section(title, subtitle):
    """A bold heading with a short grey description under it."""
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def show_result(percent):
    """Show the colored verdict, then probability and verdict side by side."""
    is_spam = percent >= 50
    if is_spam:
        st.error("**SPAM** - this message looks like spam.")
    else:
        st.success("**NOT SPAM** - this message looks safe.")

    left, right = st.columns(2)
    left.metric("Spam probability", "{:.1f}%".format(percent))
    right.metric("Prediction", "SPAM" if is_spam else "NOT SPAM")
    st.progress(min(int(percent), 100))


def show_how_it_works():
    """Short explanation of the pipeline for visitors."""
    with st.expander("How does it work?"):
        st.markdown(
            "1. **Clean:** the text is lowercased and stripped of odd symbols.\n"
            "2. **TF-IDF:** each word gets a score, high for rare spam-like "
            "words such as *prize*, low for common words such as *the*.\n"
            "3. **Naive Bayes:** the model turns those scores into a spam "
            "probability. 50% or more is labelled SPAM.\n\n"
            "Trained on the SMS Spam Collection (UCI). The model can make "
            "mistakes, especially on tricky messages."
        )


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    show_hero()

    model = load_model()
    if model is None:
        st.error("Model file not found. Run 'python train.py' first.")
        return

    show_section("Try an example", "Click one to fill the box below.")
    columns = st.columns(len(EXAMPLES))
    for column, (name, text) in zip(columns, EXAMPLES.items()):
        column.button(name, on_click=set_example, args=(text,),
                      width="stretch")

    show_section("Check a message", "Type or paste text, then click the button.")
    message = st.text_area("Your message", key="message_box",
                           max_chars=MAX_CHARS, height=150,
                           label_visibility="collapsed",
                           placeholder="Type or paste a message here...")

    if st.button("Check message", type="primary", width="stretch"):
        if message.strip() == "":
            st.warning("Please type a message first.")
        else:
            percent = check_message(model, message)
            if percent is None:
                st.warning("That message has no letters or numbers to check.")
            else:
                show_result(percent)

    show_how_it_works()
    st.markdown(
        '<div class="footer">Built with Python, scikit-learn and Streamlit '
        "&nbsp;|&nbsp; by munala-dev</div>",
        unsafe_allow_html=True,
    )


main()