import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load GROQ_API_KEY and optional GROQ_MODEL from a local .env file
load_dotenv()

st.set_page_config(
    page_title="Medical Information Assistant",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Medical Information Assistant")
st.write(
    "This app takes the symptom, age, and gender inputs from your "
    "medical_agent.ipynb project and provides general health information."
)

st.warning(
    "This tool cannot diagnose, prescribe medicines, or provide a prescription. "
    "For treatment and medication advice, consult a qualified healthcare professional. "
    "If you may be experiencing an emergency, seek urgent medical care."
)

# Read secrets safely: Streamlit deployment secrets first, then local .env
def get_secret(name, default=None):
    try:
        value = st.secrets.get(name, default)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name, default)

api_key = get_secret("GROQ_API_KEY")
default_model = get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")

with st.form("medical_information_form"):
    symptoms = st.text_area(
        "Enter symptoms",
        placeholder="Describe the symptoms...",
        height=120
    )
    age = st.number_input("Age", min_value=1, max_value=120, value=25)
    gender = st.selectbox(
        "Gender",
        ["Prefer not to say", "Female", "Male", "Other"]
    )
    allergies = st.text_area(
        "Allergies or relevant medical conditions (optional)",
        placeholder="Mention any known allergies or conditions."
    )
    duration = st.text_input(
        "How long have you had these symptoms? (optional)"
    )
    submitted = st.form_submit_button(
        "Get General Health Information",
        type="primary",
        use_container_width=True
    )

if submitted:
    if not symptoms.strip():
        st.error("Please enter your symptoms.")
    elif not api_key:
        st.error(
            "GROQ_API_KEY was not found. Add it to your local .env file "
            "or to Streamlit deployment secrets."
        )
    else:
        prompt = f"""
You are a cautious health-information assistant. Provide general educational
information only; do not diagnose, prescribe medicines, suggest drug names or
dosages, or create a prescription.

User-provided information:
Symptoms: {symptoms}
Age: {age}
Gender: {gender}
Duration: {duration or "Not provided"}
Allergies / relevant conditions: {allergies or "Not provided"}

Respond with these sections:
1. General possible explanations (clearly say these are not diagnoses)
2. Low-risk general self-care information, where appropriate
3. Warning signs that require urgent medical attention
4. When to contact a qualified healthcare professional
5. Questions the user may ask their clinician

Be cautious and do not assume facts that were not provided. If symptoms could
indicate an emergency, advise the user to seek urgent medical care.
"""

        try:
            with st.spinner("Generating general health information..."):
                llm = ChatGroq(
                    model=default_model,
                    api_key=api_key,
                    temperature=0.2
                )
                result = llm.invoke(prompt)

            st.subheader("General Health Information")
            st.markdown(result.content)
            st.caption(
                "AI-generated educational information only. It is not a diagnosis "
                "or a substitute for professional medical advice."
            )

        except Exception as exc:
            st.error(
                "The request could not be completed. Check your Groq API key, "
                "model name, internet connection, and installed packages."
            )
            st.code(str(exc))

st.divider()
st.caption("Medical Information Assistant | Built with Streamlit, LangChain and Groq")
