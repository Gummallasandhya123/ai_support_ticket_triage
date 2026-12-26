# AI Support Ticket Triage Assistant

Hybrid customer support ticket triage tool combining deterministic rule-based priority guardrails (`P1`, `P2`, `P3`) with Groq LLM classification, summarization, and draft replies in Streamlit.

## Flow
`tickets.csv` → Rule Guardrail (`check_priority`) → Groq LLM JSON Output → Streamlit Metrics & Table → `triage_report.csv` Export

## Tech Stack
- Python, Pandas, Streamlit, Groq API, python-dotenv

## Run Locally
```bash
pip install streamlit pandas groq python-dotenv
streamlit run app.py