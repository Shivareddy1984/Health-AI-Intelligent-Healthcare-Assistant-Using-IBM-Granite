import os
import streamlit as st
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ✅ NEW IMPORTS: watsonx.ai SDK
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

# Load environment variables from .env (if present)
load_dotenv()

# 🔐 CREDENTIALS – FILL THESE WITH YOUR REAL VALUES
WATSONX_API_KEY = "qOiv1tY4du_YLF6xCPZXJLee6hUdd6wLkjlqtW7dJ0FC"
WATSONX_PROJECT_ID = "12fc4224-134f-4111-bef8-68b1010d98fd"
WATSONX_URL = "https://eu-de.ml.cloud.ibm.com"

# Fail early if required creds are missing (helpful during dev)
if not WATSONX_API_KEY or not WATSONX_PROJECT_ID:
    MISSING_CREDS = True
else:
    MISSING_CREDS = False


@st.cache_resource
def init_granite_model():
    """
    Initialize and return the IBM Granite model via watsonx.ai.
    Cached so we don't re-init on each interaction.
    """
    if MISSING_CREDS:
        return None

    # Generation parameters for Granite
    parameters = {
        "decoding_method": "greedy",
        "max_new_tokens": 1024,
        "min_new_tokens": 10,
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 50,
        "repetition_penalty": 1.1,
    }

    try:
        # Create credentials + API client
        creds = Credentials(
            api_key=WATSONX_API_KEY,
            url=WATSONX_URL,
        )
        client = APIClient(credentials=creds)
        client.set.default_project(WATSONX_PROJECT_ID)

        # Initialize Granite model (instruct/chat variant)
        model = ModelInference(
            model_id="ibm/granite-3-3-8b-instruct",  # you can change model here if needed
            api_client=client,
            params=parameters,
        )
        return model
    except Exception as e:
        st.error(f"Failed to initialize IBM Granite model: {e}")
        return None


def safe_generate_text(model, prompt):
    """
    Wrap model.generate_text with error handling and timeout-safety.
    Returns a string; on failure returns a helpful message.
    """
    if model is None:
        return "Model is not initialized. Please set WATSONX_API_KEY, WATSONX_PROJECT_ID (and optionally WATSONX_URL)."

    try:
        result = model.generate_text(prompt=prompt)

        # Granite via watsonx.ai usually returns a plain string
        if isinstance(result, str):
            return result

        # Some SDK responses may be dict-like
        if isinstance(result, dict):
            return result.get("generated_text") or result.get("text") or str(result)

        return str(result)
    except Exception as e:
        st.warning(f"Warning: model call failed: {e}")
        return "Sorry — I couldn't reach the language model right now. Please try again later."


def load_sample_patient_data():
    """Load sample patient data for demonstration and ensure numeric columns."""
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=90, freq='D')

    data = {
        'date': dates,
        'heart_rate': np.random.normal(75, 10, 90),
        'blood_pressure_systolic': np.random.normal(120, 15, 90),
        'blood_pressure_diastolic': np.random.normal(80, 8, 90),
        'blood_glucose': np.random.normal(100, 20, 90),
        'weight_kg': np.random.normal(70, 5, 90),
        'sleep_hours': np.random.normal(7, 1.5, 90),
        'symptoms': np.random.choice(['None', 'Fatigue', 'Headache', 'Dizziness', 'Nausea', 'Chest Pain'], 90)
    }

    df = pd.DataFrame(data)

    # Ensure numeric types
    numeric_cols = ['heart_rate', 'blood_pressure_systolic', 'blood_pressure_diastolic',
                    'blood_glucose', 'weight_kg', 'sleep_hours']
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

    return df


# Prediction, treatment, and query functions use the cached model + safe_generate_text
def predict_disease(patient_data, symptoms, age, gender, medical_history):
    """Use IBM Granite to predict potential diseases based on patient data"""
    model = init_granite_model()

    if not isinstance(patient_data, pd.DataFrame) or patient_data.empty:
        avg_heart_rate = "Unknown"
        avg_bp_systolic = "Unknown"
        avg_bp_diastolic = "Unknown"
        avg_glucose = "Unknown"
        recent_symptoms = "None"
    else:
        avg_heart_rate = f"{patient_data['heart_rate'].mean():.1f}"
        avg_bp_systolic = f"{patient_data['blood_pressure_systolic'].mean():.1f}"
        avg_bp_diastolic = f"{patient_data['blood_pressure_diastolic'].mean():.1f}"
        avg_glucose = f"{patient_data['blood_glucose'].mean():.1f}"
        recent_symptoms = patient_data['symptoms'].mode()[0] if not patient_data['symptoms'].mode().empty else "None"

    prediction_prompt = f"""
As a medical AI assistant, predict potential health conditions based on the following patient data:

Current Symptoms: {symptoms}
Age: {age}
Gender: {gender}
Medical History: {medical_history}

Recent Health Metrics:
- Average Heart Rate: {avg_heart_rate} bpm
- Average Blood Pressure: {avg_bp_systolic}/{avg_bp_diastolic} mmHg
- Average Blood Glucose: {avg_glucose} mg/dL
- Recently Reported Symptoms: {recent_symptoms}

Format your response as:
1. Potential condition name
2. Likelihood (High/Medium/Low)
3. Brief explanation
4. Recommended next steps

Provide the top 3 most likely conditions based on the data provided.
"""
    return safe_generate_text(model, prediction_prompt)


def generate_treatment_plan(condition, patient_data, age, gender, medical_history):
    """Generate personalized treatment plans based on condition and patient data"""
    model = init_granite_model()

    treatment_prompt = f"""
As a medical AI assistant, generate a personalized treatment plan for the following scenario:

Patient Profile:
- Condition: {condition}
- Age: {age}
- Gender: {gender}
- Medical History: {medical_history}

Create a comprehensive, evidence-based treatment plan that includes:
1. Recommended medications (include dosage guidelines if appropriate)
2. Lifestyle modifications
3. Follow-up testing and monitoring
4. Dietary recommendations
5. Physical activity guidelines
6. Mental health considerations

Format this as a clear, structured treatment plan that follows current medical guidelines while being personalized to this patient's specific needs.
"""
    return safe_generate_text(model, treatment_prompt)


def answer_patient_query(query):
    """Use IBM Granite to answer patient health questions"""
    model = init_granite_model()

    query_prompt = f"""
As a healthcare AI assistant, provide a helpful, accurate, and evidence-based response to the following patient question:

PATIENT QUESTION: {query}

Provide a clear, empathetic response that:
- Directly addresses the question
- Includes relevant medical facts
- Acknowledges limitations (when appropriate)
- Suggests when to seek professional medical advice
- Avoids making definitive diagnoses
- Uses accessible, non-technical language

RESPONSE:
"""
    return safe_generate_text(model, query_prompt)


# Streamlit UI
st.set_page_config(
    page_title="HealthAI Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
<style>
    .stApp { background-color: #f0f8ff; }
    .report-title { color: #2c3e50; font-size: 2.0em; }
</style>
""",
    unsafe_allow_html=True,
)


def main():
    st.title("🩺 HealthAI - Intelligent Healthcare Assistant")
    st.markdown("---")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "patient_data" not in st.session_state:
        st.session_state.patient_data = load_sample_patient_data()

    if "patient_profile" not in st.session_state:
        st.session_state.patient_profile = {
            "name": "Sample Patient",
            "age": 45,
            "gender": "Female",
            "medical_history": "Hypertension, Type 2 Diabetes",
            "current_medications": "Metformin, Lisinopril",
            "allergies": "Penicillin"
        }

    # Sidebar
    with st.sidebar:
        st.header("HealthAI Features")
        tab_selection = st.radio(
            "Select Function",
            ["Patient Chat", "Disease Prediction", "Treatment Plans", "Health Analytics"]
        )
        st.markdown("---")
        st.subheader("Patient Profile")
        st.session_state.patient_profile["name"] = st.text_input(
            "Name", value=st.session_state.patient_profile["name"]
        )
        st.session_state.patient_profile["age"] = st.number_input(
            "Age", 0, 120, value=st.session_state.patient_profile["age"]
        )
        st.session_state.patient_profile["gender"] = st.selectbox(
            "Gender", ["Male", "Female", "Other"], index=1
        )
        st.session_state.patient_profile["medical_history"] = st.text_area(
            "Medical History", value=st.session_state.patient_profile["medical_history"]
        )
        st.session_state.patient_profile["current_medications"] = st.text_area(
            "Current Medications", value=st.session_state.patient_profile["current_medications"]
        )
        st.session_state.patient_profile["allergies"] = st.text_input(
            "Allergies", value=st.session_state.patient_profile["allergies"]
        )
        st.markdown("---")
        st.info(
            """
**HealthAI Capabilities:**
- Predict Diseases Early
- Generate Personalized Treatment Plans
- Automate Patient Support
- Analyze Health Trends
"""
        )

    if MISSING_CREDS:
        st.sidebar.error(
            "IBM watsonx.ai credentials not found.\n\n"
            "Set WATSONX_API_KEY, WATSONX_PROJECT_ID (and optionally WATSONX_URL) "
            "in your environment or .env file."
        )

    # Main area
    if tab_selection == "Patient Chat":
        display_patient_chat()
    elif tab_selection == "Disease Prediction":
        display_disease_prediction()
    elif tab_selection == "Treatment Plans":
        display_treatment_plans()
    else:
        display_health_analytics()


def display_patient_chat():
    st.subheader("24/7 Patient Support")
    st.markdown("Ask any health-related question for immediate assistance.")

    for message in st.session_state.messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        with st.chat_message(role):
            st.markdown(content)

    user_input = st.chat_input("Ask your health question...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.spinner("Generating response..."):
            response = answer_patient_query(user_input)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)


def display_disease_prediction():
    st.subheader("🔬 Disease Prediction System")
    st.markdown("Enter symptoms and patient data to receive potential condition predictions.")
    current_symptoms = st.text_area(
        "Current Symptoms",
        placeholder="Describe symptoms in detail (e.g., persistent headache, fatigue, mild fever)..."
    )

    if st.button("Generate Prediction"):
        if not current_symptoms.strip():
            st.error("Please describe the current symptoms for prediction.")
            return

        with st.spinner("Analyzing symptoms and patient data..."):
            prediction = predict_disease(
                st.session_state.patient_data,
                current_symptoms,
                st.session_state.patient_profile["age"],
                st.session_state.patient_profile["gender"],
                st.session_state.patient_profile["medical_history"]
            )

        st.markdown("### Potential Conditions")
        st.markdown(prediction)
        st.markdown("---")
        st.warning(
            "⚠️ This is an AI-generated prediction and not a medical diagnosis. "
            "Please consult with a healthcare professional."
        )


def display_treatment_plans():
    st.subheader("💊 Personalized Treatment Plan Generator")
    st.markdown("Generate customized treatment recommendations based on specific conditions.")
    condition = st.text_input(
        "Medical Condition",
        placeholder="Enter diagnosed condition (e.g., Type 2 Diabetes, Hypertension)"
    )

    if st.button("Generate Treatment Plan"):
        if not condition.strip():
            st.error("Please enter a medical condition to generate a treatment plan.")
            return

        with st.spinner("Creating personalized treatment plan..."):
            treatment_plan = generate_treatment_plan(
                condition,
                st.session_state.patient_data,
                st.session_state.patient_profile["age"],
                st.session_state.patient_profile["gender"],
                st.session_state.patient_profile["medical_history"]
            )

        st.markdown("### Personalized Treatment Plan")
        st.markdown(treatment_plan)
        st.markdown("---")
        st.warning(
            "⚠️ This treatment plan is AI-generated. Always consult with healthcare professionals "
            "before making medical decisions."
        )


def display_health_analytics():
    st.subheader("📊 Health Analytics Dashboard")
    st.markdown("Visualize and analyze patient health data trends.")
    df = st.session_state.patient_data.copy()

    col1, col2 = st.columns(2)
    with col1:
        fig_hr = px.line(
            df, x='date', y='heart_rate',
            title="Heart Rate Trend (90-Day)",
            labels={"date": "Date", "heart_rate": "Heart Rate (bpm)"}
        )
        fig_hr.update_layout(height=300)
        st.plotly_chart(fig_hr, use_container_width=True)

        fig_glucose = px.line(
            df, x='date', y='blood_glucose',
            title="Blood Glucose Trend (90-Day)",
            labels={"date": "Date", "blood_glucose": "Blood Glucose (mg/dL)"}
        )
        fig_glucose.update_layout(height=300)
        fig_glucose.add_shape(
            type="line",
            x0=df['date'].min(), x1=df['date'].max(),
            y0=120, y1=120,
            line=dict(color="red", width=1, dash="dash")
        )
        st.plotly_chart(fig_glucose, use_container_width=True)

    with col2:
        fig_bp = go.Figure()
        fig_bp.add_trace(go.Scatter(x=df['date'], y=df['blood_pressure_systolic'], name="Systolic"))
        fig_bp.add_trace(go.Scatter(x=df['date'], y=df['blood_pressure_diastolic'], name="Diastolic"))
        fig_bp.update_layout(
            title="Blood Pressure Trend (90-Day)",
            xaxis_title="Date",
            yaxis_title="Blood Pressure (mmHg)",
            height=300
        )
        st.plotly_chart(fig_bp, use_container_width=True)

        symptom_counts = df['symptoms'].value_counts()
        fig_symptoms = px.pie(
            values=symptom_counts.values,
            names=symptom_counts.index,
            title="Symptom Frequency (90-Day)"
        )
        fig_symptoms.update_layout(height=300)
        st.plotly_chart(fig_symptoms, use_container_width=True)

    # Metrics
    st.markdown("### Health Metrics Summary")
    metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
    with metrics_col1:
        st.metric(
            "Avg. Heart Rate",
            f"{df['heart_rate'].mean():.1f} bpm",
            delta=f"{df['heart_rate'].iloc[-1] - df['heart_rate'].mean():.1f}"
        )
    with metrics_col2:
        st.metric(
            "Avg. Blood Pressure",
            f"{df['blood_pressure_systolic'].mean():.1f}/{df['blood_pressure_diastolic'].mean():.1f}",
            delta=f"{df['blood_pressure_systolic'].iloc[-1] - df['blood_pressure_systolic'].mean():.1f}"
        )
    with metrics_col3:
        st.metric(
            "Avg. Blood Glucose",
            f"{df['blood_glucose'].mean():.1f} mg/dL",
            delta=f"{df['blood_glucose'].iloc[-1] - df['blood_glucose'].mean():.1f}"
        )
    with metrics_col4:
        st.metric(
            "Avg. Sleep",
            f"{df['sleep_hours'].mean():.1f} hours",
            delta=f"{df['sleep_hours'].iloc[-1] - df['sleep_hours'].mean():.1f}"
        )

    # AI-generated insights (best-effort)
    st.markdown("### AI-Generated Health Insights")
    with st.spinner("Generating insights..."):
        model = init_granite_model()
        avg_heart_rate = df['heart_rate'].mean()
        avg_bp = f"{df['blood_pressure_systolic'].mean():.1f}/{df['blood_pressure_diastolic'].mean():.1f}"
        avg_glucose = df['blood_glucose'].mean()
        common_symptoms = df['symptoms'].mode()[0] if not df['symptoms'].mode().empty else "None"

        insight_prompt = f"""
As a healthcare AI assistant, analyze the following patient data and provide meaningful health insights:

Patient Profile:
- Age: {st.session_state.patient_profile["age"]}
- Gender: {st.session_state.patient_profile["gender"]}
- Medical History: {st.session_state.patient_profile["medical_history"]}
- Current Medications: {st.session_state.patient_profile["current_medications"]}

Health Metrics (90-day average):
- Heart Rate: {avg_heart_rate:.1f} bpm
- Blood Pressure: {avg_bp} mmHg
- Blood Glucose: {avg_glucose:.1f} mg/dL
- Most Common Symptom: {common_symptoms}

Provide 3-5 key insights about this patient's health trends, potential concerns, and recommendations for improvement.
Format as bullet points.
"""
        insights = safe_generate_text(model, insight_prompt)
        st.markdown(insights)


if __name__ == "__main__":
    main()
