import streamlit as st
import requests

# Set page configuration
st.set_page_config(
    page_title="SentinelAI - Anomaly Detection & Security Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Application Theme styling / Markdown styling
st.markdown("""
<style>
    .reportview-container {
        background: #0f172a;
    }
    .main-header {
        font-size: 2.5rem;
        color: #38bdf8;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.25rem;
        color: #94a3b8;
    }
</style>
""", unsafe_allow_html=True)

# Main Title & Subtitle
st.write('<div class="main-header">SentinelAI 🛡️</div>', unsafe_allow_html=True)
st.write('<div class="sub-header">Explainable AI security copilot for IoT network anomaly detection (GIKI AI Bootcamp Capstone MVP)</div>', unsafe_allow_html=True)
st.write("---")

# Sidebar Configuration
st.sidebar.title("SentinelAI Settings")
st.sidebar.markdown("Configure model options and upload network capture datasets.")

# Model selection
model_option = st.sidebar.selectbox(
    "Choose Detection Model:",
    ("Random Forest (CICIoT2023 - Flat Baseline)", "LSTM (N-BaIoT - Sequences)", "Transformer (N-BaIoT - Sequences)")
)

# Dataset file uploader
uploaded_file = st.sidebar.file_uploader("Upload Processed Network Traffic Sample (.csv)", type=["csv"])

st.sidebar.write("---")
st.sidebar.info("Note: Raw dataset downloads are gitignored and managed via Colab. Load downsampled evaluation CSV files here for inference.")

# Layout Columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📊 Network Traffic & Threat Analysis")
    # TODO: Create a placeholder table/dataframe displaying the uploaded CSV sample.
    st.info("Upload a CSV file in the sidebar to inspect network packet samples and run anomaly detection models.")
    
    st.write("### Model Predictions")
    # TODO: Render metric scores, confidence gauges, and attack classification outcomes.
    st.markdown("""
    | Sample ID | Timestamp | Predicted Class | Confidence | Alert Level |
    |---|---|---|---|---|
    | *N/A* | *N/A* | *No data uploaded* | *N/A* | *N/A* |
    """)

    st.write("### Explainable AI (SHAP Feature Importances)")
    # TODO: Embed SHAP summary plots or waterfall plots computed from backend APIs.
    st.warning("SHAP feature attribution charts will render here after executing predictions.")

with col2:
    st.subheader("🔍 MITRE ATT&CK Threat Mapping")
    # TODO: Display mapped tactic description, technique names, and security mitigations.
    st.info("Threat mapping to the MITRE ATT&CK matrix will populate here upon detection of malicious traffic.")
    
    st.write("---")
    
    st.subheader("💬 Copilot Security Assistant")
    st.markdown("Ask the SentinelAI Copilot about detected anomalies, feature importance weights, or mitigation strategies.")
    
    # Simple chat component placeholders
    # TODO: Implement chat state management and integrate backend groq_assistant API.
    st.text_area("Copilot Transcript", value="[System] SentinelAI copilot loaded. Ready to analyze threats...", height=250, disabled=True)
    user_input = st.text_input("Enter your prompt for the Copilot (e.g. 'Explain why this sample was flagged as Mirai'):")
    
    if st.button("Send Prompt"):
        # TODO: Trigger backend API call and update transcript.
        st.info(f"Prompt sent: {user_input}")
