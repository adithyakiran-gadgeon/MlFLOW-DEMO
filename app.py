import os

import streamlit as st
from dotenv import load_dotenv

from flow_app.mlflow_setup import start_flow_session
from flow_app.pipeline import run_pipeline


load_dotenv()


st.set_page_config(page_title="Flow Summarizer", layout="centered")
st.title("Flow Summarizer")


experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "flow-summarizer")
if "flow_session" not in st.session_state:
    st.session_state.flow_session = start_flow_session(experiment_name=experiment_name)

flow_session = st.session_state.flow_session

# Parameters section
st.subheader("Parameters")
col1, col2 = st.columns(2)
with col1:
    model = st.text_input("Model", value="llama-3.3-70b-versatile")
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.3, step=0.05)
with col2:
    top_p = st.slider("Top P", min_value=0.0, max_value=1.0, value=0.9, step=0.05)
    max_tokens = st.slider("Max Tokens", min_value=64, max_value=2048, value=512, step=32)

mode = st.selectbox("Mode", options=["code_nodes", "llm_loop"], index=0)

st.divider()

# Input section
st.subheader("Input")
text = st.text_area("Text to summarize", height=250, placeholder="Paste text here...")

# Run button
run_clicked = st.button("Run", type="primary", disabled=not text.strip(), use_container_width=True)

st.divider()

# Output section
st.subheader("Output")
output_box = st.empty()

if run_clicked:
    try:
        with st.spinner("Processing..."):
            res = run_pipeline(
                text=text,
                session_id=flow_session.session_id,
                temperature=float(temperature),
                top_p=float(top_p),
                max_tokens=int(max_tokens),
                model=model.strip(),
                mode=mode,
                judge_model="llama-3.1-8b-instant",
                judge_temperature=0.0,
            )
            summary = res["summary"]
            output_box.text_area("Summary", value=summary, height=250, disabled=True)
            st.success(f"✓ Logged to MLflow (run_id: {res['run_id']})")
    except Exception as e:
        st.error(f"Error: {str(e)}")

