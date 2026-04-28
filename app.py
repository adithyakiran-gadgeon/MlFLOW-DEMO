import os

import streamlit as st
from dotenv import load_dotenv

from flow_app.mlflow_setup import start_flow_session
from flow_app.pipeline import run_pipeline
from flow_app.comparison import print_comparison_guide


load_dotenv()


st.set_page_config(page_title="Flow Summarizer (MLflow)", layout="wide")
st.title("Flow Summarizer")
st.caption("A traced multi-node pipeline where all node inputs/outputs are visible in MLflow.")


experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "flow-summarizer")
if "flow_session" not in st.session_state:
    st.session_state.flow_session = start_flow_session(experiment_name=experiment_name)

flow_session = st.session_state.flow_session

with st.sidebar:
    st.subheader("Run settings")
    st.text_input("Session ID", value=flow_session.session_id, key="session_id_input")
    mode = st.selectbox("mode", options=["code_nodes", "llm_loop"], index=0)
    temperature = st.slider("temperature", min_value=0.0, max_value=2.0, value=0.3, step=0.05)
    top_p = st.slider("top_p", min_value=0.0, max_value=1.0, value=0.9, step=0.05)
    max_tokens = st.slider("max_tokens", min_value=64, max_value=2048, value=512, step=32)
    model = st.text_input("model", value="llama-3.3-70b-versatile")
    st.divider()
    st.subheader("Judge settings")
    judge_model = st.text_input("judge_model", value="llama-3.1-8b-instant")
    judge_temperature = st.slider("judge_temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
    st.divider()
    st.subheader("📊 Comparison Guide")
    if st.button("Show MLflow Comparison Guide"):
        print_comparison_guide()
        st.success("Guide printed to console! Open MLflow UI to compare runs.")
    st.info(
        "💡 **Compare runs in MLflow UI:**\n\n"
        "1. Go to http://localhost:5000\n"
        "2. Select 2-3 runs by clicking checkboxes\n"
        "3. Click 'Compare' button\n\n"
        "**Compare by:**\n"
        "• Prompt version (tags.prompt.version)\n"
        "• Model (params.model)\n"
        "• Judge scores (metrics)\n"
        "• Session ID (tags.session_id)"
    )

col_in, col_out = st.columns(2, gap="large")

with col_in:
    st.subheader("Input")
    text = st.text_area("Text to summarize", height=320, placeholder="Paste text here...")
    run_clicked = st.button("Run pipeline", type="primary", disabled=not text.strip())

with col_out:
    st.subheader("Output")
    output_box = st.empty()
    run_info = st.empty()
    meta_box = st.empty()

if run_clicked:
    try:
        res = run_pipeline(
            text=text,
            session_id=st.session_state.session_id_input,
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_tokens),
            model=model.strip(),
            mode=mode,
            judge_model=judge_model.strip(),
            judge_temperature=float(judge_temperature),
        )
        summary = res["summary"]
        meta = res.get("meta", {})
        output_box.text_area("Final summary", value=summary, height=220, disabled=True)
        run_info.success(f"Logged to MLflow run_id={res['run_id']} (session_id={res['session_id']})")
        with meta_box.container():
            st.write("**Model ID**")
            st.code(str(meta.get("model_id", "")))
            st.write("**System prompt**")
            st.code(str(meta.get("system_prompt", "")))
            if meta.get("judge") is not None:
                st.write("**Judge model ID**")
                st.code(str(meta.get("judge_model_id", "")))
                st.write("**Judge system prompt**")
                st.code(str(meta.get("judge_system_prompt", "")))
                st.write("**Judge scores**")
                st.json(meta.get("judge", {}))
            st.write("**Total time**")
            st.write(f"{int(meta.get('total_time_ms', 0))} ms")
            st.write("**Time split by node**")
            st.json(meta.get("time_breakdown_ms", {}))

        st.divider()
        st.subheader("Pipeline internals (also in MLflow traces)")
        for node in res["nodes"]:
            with st.expander(node["name"], expanded=False):
                st.write("**Inputs**")
                st.json(node["inputs"])
                st.write("**Outputs**")
                st.json(node["outputs"])
                if node.get("attributes"):
                    st.write("**Attributes**")
                    st.json(node["attributes"])
    except Exception as e:
        st.error(str(e))

