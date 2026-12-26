import json
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="Support Ticket Triage AI", layout="wide")
st.title("AI Support Ticket Triage Assistant")
st.caption("Rule-based priority guardrails + LLM category & draft reply")

# Sidebar lo API key (.env lo unte automatic ga teesukuntundi)
env_key = os.getenv("GROQ_API_KEY", "")
api_key = st.sidebar.text_input(
    "Enter Groq API Key",
    value=env_key,
    type="password",
    help="console.groq.com nundi teesukunna gsk_ key paste cheyandi",
)

model_name = st.sidebar.selectbox(
    "Groq Model",
    ["llama-3.1-8b-instant", "llama3-8b-8192"],
    index=0,
)


def check_priority(text: str) -> str:
    """Deterministic keyword guardrail so critical cases are not missed."""
    lowered = str(text).lower()
    if any(
        word in lowered
        for word in ["hacked", "payment failed", "fraud", "deducted", "breach", "scam"]
    ):
        return "P1 - CRITICAL (Auto-Escalate)"
    if any(
        word in lowered
        for word in ["return", "refund", "damaged", "late", "where is my order", "delay"]
    ):
        return "P2 - MEDIUM"
    return "P3 - LOW"


def analyze_with_ai(client: Groq, message: str, model: str) -> dict:
    prompt = f"""
You are a customer support triage assistant. Analyze this ticket message:
"{message}"

Return ONLY valid JSON in this exact format:
{{
    "category": "Billing | Order Status | Returns | Security | General",
    "summary": "1 short sentence summary",
    "draft_reply": "Polite 2-sentence response to the customer"
}}
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)
        return {
            "category": parsed.get("category", "General"),
            "summary": parsed.get("summary", "No summary returned"),
            "draft_reply": parsed.get(
                "draft_reply",
                "Thank you for contacting us. Our team is reviewing your request.",
            ),
        }
    except Exception as exc:
        return {
            "category": "General",
            "summary": f"Fallback used ({type(exc).__name__})",
            "draft_reply": (
                "Thank you for contacting us. Our support team is reviewing "
                "your ticket and will update you shortly."
            ),
        }


uploaded_file = st.file_uploader("Upload tickets.csv", type=["csv"])

if uploaded_file and api_key:
    df = pd.read_csv(uploaded_file)
    required_cols = {"ticket_id", "customer_name", "message"}

    if not required_cols.issubset(set(df.columns)):
        st.error(
            f"CSV lo ee columns undali: {', '.join(sorted(required_cols))}"
        )
    else:
        st.write(f"Loaded **{len(df)}** tickets.")
        if st.button("Run AI Triage", type="primary"):
            client = Groq(api_key=api_key)
            results = []

            progress = st.progress(0)
            total = max(len(df), 1)

            for idx, (_, row) in enumerate(df.iterrows(), start=1):
                priority = check_priority(row["message"])
                ai_data = analyze_with_ai(client, row["message"], model_name)
                results.append(
                    {
                        "Ticket ID": row["ticket_id"],
                        "Customer": row["customer_name"],
                        "Priority": priority,
                        "Category": ai_data["category"],
                        "Summary": ai_data["summary"],
                        "Draft Reply": ai_data["draft_reply"],
                    }
                )
                progress.progress(idx / total)

            result_df = pd.DataFrame(results)
            st.success("Triage Completed!")

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Tickets", len(result_df))
            col2.metric(
                "P1 Critical",
                int(result_df["Priority"].str.contains("P1").sum()),
            )
            col3.metric(
                "P2 Medium",
                int(result_df["Priority"].str.contains("P2").sum()),
            )

            st.dataframe(result_df, use_container_width=True)

            st.download_button(
                label="Download Triage Report (CSV)",
                data=result_df.to_csv(index=False),
                file_name="triage_report.csv",
                mime="text/csv",
            )
elif not api_key:
    st.info("Left sidebar lo mee Groq API key paste chesi, `tickets.csv` upload cheyandi.")
else:
    st.info("`tickets.csv` file upload chesi **Run AI Triage** click cheyandi.")