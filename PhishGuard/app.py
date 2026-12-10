"""PhishGuard - Streamlit interface.   Run:  streamlit run app.py"""
import streamlit as st

import config
from src.classifier import PhishingClassifier

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="centered")

EXAMPLES = {
    "(write your own)": "",
    "Example: suspicious": ("URGENT: Your PayPal account has been suspended. Verify your password "
                            "immediately at http://secure-login-update.com or your account will be closed."),
    "Example: normal": ("Hi Sara, the team meeting is moved to 3 pm tomorrow in room 204. "
                        "Please bring the project report. Thanks."),
}


@st.cache_resource
def get_model():
    if not config.MODEL_PATH.exists():
        return None
    return PhishingClassifier.load()


st.title("🛡️ PhishGuard: Phishing Email Detector")
st.caption("Paste an email or message and PhishGuard will predict whether it is phishing or legitimate.")

model = get_model()
if model is None:
    st.error("No trained model found. Run `python 02_train_model.py` first, then reload this page.")
    st.stop()

choice = st.selectbox("Try an example (optional)", list(EXAMPLES))
text = st.text_area("Email / message text", value=EXAMPLES[choice], height=200,
                    placeholder="Paste an email or message here...")

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("Please paste some text first.")
    else:
        result = model.predict(text)
        if result["label"] == "Phishing":
            st.error(f"Prediction: **Phishing**")
        else:
            st.success(f"Prediction: **Legitimate**")
        st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
        st.progress(min(max(result["p_phishing"], 0.0), 1.0),
                    text=f"Phishing probability: {result['p_phishing'] * 100:.1f}%")

        st.subheader("Warnings")
        if result["warnings"]:
            for category, hits in result["warnings"].items():
                st.warning(f"**{category}**: {', '.join(hits)}")
        else:
            st.info("No suspicious keywords found.")

        if result["top_words"]:
            st.subheader("Words that raised the phishing score")
            st.write(", ".join(f"`{w}`" for w, _ in result["top_words"]))

st.divider()
st.caption("⚠️ This result is a prediction, not a guarantee of safety. PhishGuard only reads the "
           "pasted text - it does not check attachments, sender headers or link reputation. "
           "Be careful with unexpected requests and links.")
