# Flow: MLflow Tracing + Summarization Playground

An experimental summarization app to explore MLflow GenAI features:

- **Tracing**: each pipeline node is a span with visible inputs/outputs
- **Tracking**: parameters, artifacts, and outputs are stored in MLflow
- **Sessions**: runs are tagged with a stable `session_id`
- **Prompt versioning**: attempts to use MLflow Prompt Registry when available; otherwise logs prompt templates as artifacts

## What you get

Pipeline nodes (each visible as a span in the MLflow UI):

1. Stopword removal
2. Tokenization
3. Structuring (JSON)
4. LLM summarization (Groq `llama-3.3-70b-versatile` via OpenAI-compatible API)

## Setup

```bash
cd /home/adithya/Documents/Flow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put your Groq API key into `.env`:

```bash
GROQ_API_KEY=your_key_here
```

## Run MLflow UI

```bash
./scripts/run_mlflow_ui.sh
```

Then open the MLflow UI shown in the terminal (default: `http://127.0.0.1:5000`).

## Run the app

```bash
./scripts/run_app.sh
```

The Streamlit app will print a local URL (default: `http://localhost:8501`).

## Notes

- Data is stored locally under `./mlruns/` (tracking + trace data).
- If your MLflow build doesn’t support Prompt Registry in OSS mode, the app will still **log prompt templates and versions as artifacts** under the run.
## Comparing Runs & Prompts

All runs are logged with comprehensive metrics and tags for **native MLflow comparison**:

✅ **Compare different prompts** - Same input, different prompt templates  
✅ **Compare different models** - Same prompt, different LLMs  
✅ **Compare hyperparameters** - Temperature, top_p, max_tokens, etc.  
✅ **Judge score comparison** - Faithfulness, clarity, conciseness scores  
✅ **Performance metrics** - Latency, token usage, time breakdown  

See [COMPARISON_GUIDE.md](COMPARISON_GUIDE.md) for detailed instructions on:
- Using MLflow's native comparison UI
- Setting up comparison experiments
- Filtering and analyzing runs programmatically
- Best practices for A/B testing prompts and models
