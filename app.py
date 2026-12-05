import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Based on medical_agent(1).ipynb:
# Load API key -> collect symptoms/age/gender -> build prompt
# -> llm.invoke(prompt) -> display response.

load_dotenv()

st.set_page_config(
    page_title="Medical Agent",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Medical Agent")
st.write("Enter your symptoms and basic details to receive general health information.")

st.warning(
    "This application provides general educational information only. "
    "It cannot diagnose a condition, prescribe medicines, or recommend dosages. "
    "Consult a qualified healthcare professional for medical decisions. "
    "If you may be experiencing an emergency, seek urgent medical care."
)


def get_setting(name, default=None):
    """Read Streamlit Cloud Secrets first, then local environment variables."""
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name, default)


groq_api_key = get_setting("GROQ_API_KEY")
model_name = get_setting("GROQ_MODEL", "openai/gpt-oss-120b")

with st.form("medical_agent_form"):
    symptoms = st.text_area(
        "Enter symptoms:",
        placeholder="Describe the symptoms you are experiencing...",
        height=120
    )

    age = st.number_input(
        "Age:", min_value=1, max_value=120, value=25, step=1
    )

    gender = st.selectbox(
        "Gender:", ["Prefer not to say", "Female", "Male", "Other"]
    )

    allergies = st.text_area(
        "Allergies or medicine sensitivities (optional):",
        placeholder="Mention any known allergies or sensitivities..."
    )

    submitted = st.form_submit_button(
        "Get General Health Information",
        type="primary",
        use_container_width=True
    )

if submitted:
    if not symptoms.strip():
        st.error("Please enter your symptoms.")
    elif not groq_api_key:
        st.error(
            "Groq API key not found. For local use, add GROQ_API_KEY to "
            ".env. For Streamlit Cloud, add it under App settings → Secrets."
        )
    else:
        prompt = f"""
Act as a cautious health-information assistant.

User details:
Symptoms: {symptoms}
Age: {age}
Gender: {gender}
Known allergies or medicine sensitivities: {allergies or "Not provided"}

Provide general educational information only. Do not diagnose the user.
Do not recommend, name, or prescribe medicines, provide dosages, or create
a prescription. This response is not a substitute for an examination by
a qualified healthcare professional.

Use these headings:
1. General information about the symptoms
2. Possible explanations (clearly state these are not diagnoses)
3. General self-care measures, if appropriate
4. Warning signs that need urgent medical attention
5. When to consult a qualified healthcare professional

Be cautious and do not assume medical history or facts not provided.
If symptoms could indicate an emergency, advise the user to seek urgent care.
"""

        try:
            with st.spinner("Generating general health information..."):
                llm = ChatGroq(
                    model=model_name,
                    api_key=groq_api_key,
                    temperature=0.2
                )
                response = llm.invoke(prompt)

            st.subheader("General Health Information")
            st.markdown(response.content)
            st.caption(
                "AI-generated educational information only; not a diagnosis, "
                "prescription, or substitute for professional medical care."
            )

        except Exception as error:
            st.error(
                "The request could not be completed. Check your Groq API key, "
                "model ID, internet connection, and installed packages."
            )
            st.code(str(error))

st.divider()
st.caption("Medical Agent | Streamlit + LangChain + Groq")
