import os
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).parent
DB_PATH = Path(os.getenv("BIZFLOW_DB_PATH", APP_DIR / "bizflow.db"))
MODEL_PATH = APP_DIR / "models" / "bizflow_category_model.joblib"
EVALUATION_PATH = APP_DIR / "models" / "evaluation_summary.json"

st.set_page_config(
    page_title="BizFlow AI | Business Operations Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORY_DEPARTMENTS = {
    "Customer Support": "Customer Support",
    "Sales": "Sales",
    "Finance": "Finance & Accounting",
    "Inventory": "Inventory & Supply Chain",
    "Operations": "Operations",
}

CATEGORY_ACTIONS = {
    "Customer Support": "Review the customer issue and prepare a service resolution.",
    "Sales": "Assign a sales representative to follow up with the prospect.",
    "Finance": "Route the request to finance for account or payment review.",
    "Inventory": "Check stock records and coordinate replenishment if needed.",
    "Operations": "Assign an operations owner to investigate the workflow issue.",
}

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_text TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                priority TEXT NOT NULL,
                department TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                explanation TEXT NOT NULL,
                suggested_response TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending Review',
                reviewer_note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.commit()

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def classify_request(text):
    model = load_model()
    if model is None:
        raise FileNotFoundError(
            "The trained model is missing. Add models/bizflow_category_model.joblib to the repository."
        )
    category = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    confidence = float(probabilities.max())
    return category, confidence

def assess_priority(text):
    """Transparent rules-based urgency estimate; human review is required."""
    t = text.lower()
    critical_terms = ["system down", "safety risk", "data breach", "security breach",
                      "fraud in progress", "business stopped", "critical outage"]
    high_terms = ["urgent", "asap", "immediately", "overdue", "cannot operate",
                  "major disruption", "large financial loss", "deadline today"]
    medium_terms = ["delayed", "complaint", "missing", "incorrect", "blocked",
                    "payment issue", "stockout", "stock out"]
    if any(term in t for term in critical_terms):
        return "Critical", "A critical-risk phrase was detected in the request."
    if any(term in t for term in high_terms):
        return "High", "An urgency or significant-impact phrase was detected."
    if any(term in t for term in medium_terms):
        return "Medium", "A service, payment, delay, or availability issue was detected."
    return "Low", "No configured urgency indicators were detected."

def build_explanation(category, confidence, priority, priority_reason, department):
    confidence_text = f"{confidence:.0%}"
    return (
        f"The NLP classifier assigned the request to {category} "
        f"({confidence_text} model confidence). The routing rule maps this category "
        f"to {department}. Priority was estimated as {priority}: {priority_reason} "
        "These are recommendations, not final decisions."
    )

def generate_response(category, priority, request_text):
    opening = "Thank you for contacting our team. "
    if category == "Customer Support":
        body = "We have received your support request and our team will review the issue."
    elif category == "Sales":
        body = "Thank you for your interest. A member of our sales team will follow up with you."
    elif category == "Finance":
        body = "Our finance team will review the account or payment details and follow up."
    elif category == "Inventory":
        body = "Our inventory team will check availability and review the appropriate next steps."
    else:
        body = "Our operations team will review the request and coordinate the next steps."
    urgency = " We are prioritizing this request for prompt review." if priority in ["Critical", "High"] else ""
    return opening + body + urgency + " We will provide an update once the review is complete."

def create_request(request_text):
    category, confidence = classify_request(request_text)
    priority, priority_reason = assess_priority(request_text)
    department = CATEGORY_DEPARTMENTS.get(category, "Operations")
    recommendation = CATEGORY_ACTIONS.get(category, "Review and assign an appropriate owner.")
    explanation = build_explanation(category, confidence, priority, priority_reason, department)
    suggested_response = generate_response(category, priority, request_text)
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        cur = conn.execute("""
            INSERT INTO requests (
                request_text, category, confidence, priority, department,
                recommendation, explanation, suggested_response, status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Pending Review', ?, ?)
        """, (request_text, category, confidence, priority, department,
              recommendation, explanation, suggested_response, now, now))
        conn.commit()
        return cur.lastrowid

def fetch_requests():
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM requests ORDER BY created_at DESC", conn)

def update_request(request_id, status, reviewer_note):
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute("""
            UPDATE requests
            SET status=?, reviewer_note=?, updated_at=?
            WHERE id=?
        """, (status, reviewer_note, now, int(request_id)))
        conn.commit()

def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)

init_db()

with st.sidebar:
    st.title("⚡ BizFlow AI")
    st.caption("Business Operations & Decision Assistant")
    page = st.radio(
        "Navigation",
        ["Executive Dashboard", "AI Request Analyzer", "Request Management",
         "Approval Center", "Analytics & Model"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("ITAI-2372 • Applied AI Project")
    st.caption("AI recommendations require human review.")

st.title(page)

if page == "Executive Dashboard":
    st.write("Monitor incoming business requests and the decisions awaiting review.")
    df = fetch_requests()
    total = len(df)
    pending = int((df["status"] == "Pending Review").sum()) if total else 0
    approved = int((df["status"] == "Approved").sum()) if total else 0
    high_critical = int(df["priority"].isin(["High", "Critical"]).sum()) if total else 0
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total requests", total)
    with c2: metric_card("Pending review", pending)
    with c3: metric_card("Approved", approved)
    with c4: metric_card("High / critical", high_critical)
    st.subheader("Request activity")
    if total:
        left, right = st.columns(2)
        with left:
            by_category = df["category"].value_counts().rename_axis("Category").reset_index(name="Requests")
            st.plotly_chart(px.bar(by_category, x="Category", y="Requests", title="Requests by category"), use_container_width=True)
        with right:
            by_priority = df["priority"].value_counts().rename_axis("Priority").reset_index(name="Requests")
            st.plotly_chart(px.pie(by_priority, names="Priority", values="Requests", title="Priority distribution"), use_container_width=True)
        st.subheader("Recent requests")
        st.dataframe(df[["id","created_at","category","priority","department","status"]].head(8), use_container_width=True, hide_index=True)
    else:
        st.info("No requests yet. Open AI Request Analyzer to submit your first business request.")

elif page == "AI Request Analyzer":
    st.write("Submit a business request. BizFlow AI will classify it and recommend a next step.")
    with st.form("request_form", clear_on_submit=True):
        request_text = st.text_area(
            "Business request",
            placeholder="Example: A customer reports that they were charged twice and needs the invoice corrected.",
            height=150,
        )
        submitted = st.form_submit_button("Analyze and submit for review", type="primary")
    if submitted:
        if len(request_text.strip()) < 12:
            st.error("Please enter a little more detail (at least 12 characters).")
        else:
            try:
                request_id = create_request(request_text.strip())
                st.success(f"Request BF-{request_id:04d} analyzed and saved for human review.")
                saved = fetch_requests().query("id == @request_id").iloc[0]
                a, b, c = st.columns(3)
                a.metric("Predicted category", saved["category"])
                b.metric("Model confidence", f"{saved['confidence']:.1%}")
                c.metric("Estimated priority", saved["priority"])
                st.markdown("#### Recommended routing")
                st.write(f"**Department:** {saved['department']}")
                st.write(f"**Suggested action:** {saved['recommendation']}")
                st.markdown("#### Why the system recommended this")
                st.info(saved["explanation"])
                st.markdown("#### Suggested response")
                st.text_area("Draft for human review", value=saved["suggested_response"], height=110, disabled=True)
                st.warning("No message is sent and no external action is taken automatically. A human reviewer must approve the recommendation.")
            except Exception as exc:
                st.error(f"Analysis could not be completed: {exc}")

elif page == "Request Management":
    df = fetch_requests()
    if df.empty:
        st.info("No requests have been submitted yet.")
    else:
        f1, f2, f3 = st.columns(3)
        category_filter = f1.selectbox("Category", ["All"] + sorted(df["category"].unique().tolist()))
        status_filter = f2.selectbox("Status", ["All"] + sorted(df["status"].unique().tolist()))
        priority_filter = f3.selectbox("Priority", ["All", "Critical", "High", "Medium", "Low"])
        filtered = df.copy()
        if category_filter != "All": filtered = filtered[filtered["category"] == category_filter]
        if status_filter != "All": filtered = filtered[filtered["status"] == status_filter]
        if priority_filter != "All": filtered = filtered[filtered["priority"] == priority_filter]
        st.dataframe(
            filtered[["id","created_at","request_text","category","priority","department","status"]],
            use_container_width=True, hide_index=True
        )
        with st.expander("View full request details"):
            selected_id = st.selectbox("Request ID", filtered["id"].tolist())
            row = filtered[filtered["id"] == selected_id].iloc[0]
            st.write("**Request:**", row["request_text"])
            st.write("**AI explanation:**", row["explanation"])
            st.write("**Suggested response:**", row["suggested_response"])
            st.write("**Reviewer note:**", row["reviewer_note"] or "None")

elif page == "Approval Center":
    df = fetch_requests()
    pending_df = df[df["status"] == "Pending Review"] if not df.empty else df
    st.write("Review AI recommendations before marking a request as approved or rejected.")
    if pending_df.empty:
        st.success("There are no requests awaiting review.")
    else:
        selected_id = st.selectbox("Select pending request", pending_df["id"].tolist(),
                                   format_func=lambda x: f"BF-{int(x):04d}")
        row = pending_df[pending_df["id"] == selected_id].iloc[0]
        st.markdown(f"### Request BF-{int(row['id']):04d}")
        st.write(row["request_text"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Category", row["category"])
        c2.metric("Priority", row["priority"])
        c3.metric("Confidence", f"{row['confidence']:.1%}")
        st.write("**Department:**", row["department"])
        st.write("**Recommendation:**", row["recommendation"])
        st.info(row["explanation"])
        st.text_area("Suggested response", value=row["suggested_response"], disabled=True)
        note = st.text_area("Reviewer note / reason for decision", key=f"note_{selected_id}")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Approve recommendation", type="primary", use_container_width=True):
                update_request(selected_id, "Approved", note)
                st.success("Recommendation approved and decision recorded.")
                st.rerun()
        with b2:
            if st.button("Reject recommendation", use_container_width=True):
                update_request(selected_id, "Rejected", note)
                st.warning("Recommendation rejected and decision recorded.")
                st.rerun()

elif page == "Analytics & Model":
    st.write("Review operational patterns and the current machine-learning model information.")
    df = fetch_requests()
    if not df.empty:
        st.subheader("Operational analytics")
        left, right = st.columns(2)
        with left:
            cat = df["category"].value_counts().rename_axis("Category").reset_index(name="Requests")
            st.plotly_chart(px.bar(cat, x="Category", y="Requests", title="Request volume by category"), use_container_width=True)
        with right:
            status = df["status"].value_counts().rename_axis("Status").reset_index(name="Requests")
            st.plotly_chart(px.pie(status, names="Status", values="Requests", title="Review outcomes"), use_container_width=True)
        st.metric("Average model confidence", f"{df['confidence'].mean():.1%}")
    else:
        st.info("Operational charts will appear after requests have been submitted.")
    st.subheader("Machine-learning model")
    if EVALUATION_PATH.exists():
        import json
        with open(EVALUATION_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
        st.write(f"**Model:** {summary.get('model', 'Not specified')}")
        st.write(f"**Training dataset size:** {summary.get('dataset_rows', 'Not specified')} records")
        st.write(f"**Categories:** {', '.join(summary.get('categories', []))}")
        st.caption(summary.get("note", ""))
        st.warning("The training and test data are synthetic. Reported test performance should not be interpreted as real-world business accuracy.")
    else:
        st.info("Evaluation summary not found. Add models/evaluation_summary.json from Phase 2.")
    st.caption("Priority estimation uses transparent keyword rules and is separate from the trained category classifier.")
