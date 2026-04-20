# =============================================================================
# app.py  —  Streamlit Frontend
# Run:  streamlit run app.py --server.port 8501
# Calls FastAPI at http://localhost:8000
# =============================================================================

import streamlit as st
import requests
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
from typing import Optional, Dict, Any

# ── Config ─────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="📧 Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Helpers ────────────────────────────────────────────────────────────────────
def api_post(endpoint: str, payload: dict) -> Optional[Dict[str, Any]]:
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to FastAPI backend. Is it running on port 8000?")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"❌ API Error: {detail}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        return None


def api_get(endpoint: str) -> Optional[Dict[str, Any]]:
    try:
        r = requests.get(f"{API_BASE}{endpoint}", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to FastAPI backend. Is it running on port 8000?")
        return None
    except Exception as e:
        st.error(f"❌ Error: {e}")
        return None


def health_status() -> bool:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/emoji/96/envelope-emoji.png", width=60)
    st.title("Spam Detector")
    st.caption("Powered by TF-IDF + Logistic Regression")
    st.divider()

    # API health indicator
    is_healthy = health_status()
    if is_healthy:
        st.success("🟢 API Connected")
    else:
        st.error("🔴 API Offline")
    st.caption(f"Backend: `{API_BASE}`")
    st.divider()

    # Threshold slider
    st.subheader("⚙️ Settings")
    threshold = st.slider(
        "Spam Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Lower threshold = more aggressive spam detection. "
             "Higher threshold = more conservative.",
    )
    st.caption(f"Current: **{threshold:.2f}**  |  Default: 0.50")
    st.divider()

    st.subheader("📌 Quick Examples")
    examples = {
        "🚨 Spam: Prize winner":
            "Congratulations! You've won a FREE iPhone. Click here NOW!!!",
        "🚨 Spam: Phishing":
            "URGENT: Your bank account has been compromised. Verify immediately.",
        "✅ Ham: Work email":
            "Hi John, can we reschedule our Tuesday meeting to Thursday at 2pm?",
        "✅ Ham: Notification":
            "Your flight confirmation: AC 123 departs 8:30am from Terminal 1.",
    }
    selected_example = st.selectbox("Load an example:", ["— choose —"] + list(examples.keys()))


# ── Main area ──────────────────────────────────────────────────────────────────
st.title("📧 Email Spam Detector")
st.caption("Enter email content below. The model classifies it and explains its decision.")

tab_predict, tab_validate, tab_shap, tab_data, tab_contract = st.tabs([
    "🔍 Predict",
    "✅ Validate",
    "🐝 SHAP Explanation",
    "📊 Sample Data",
    "📄 Data Contract",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader("Classify an Email")

    # Pre-fill from sidebar example
    default_text = ""
    if selected_example != "— choose —":
        default_text = examples[selected_example]

    col_input, col_meta = st.columns([3, 1])

    with col_input:
        email_text = st.text_area(
            "Enter your email here:",
            value=default_text,
            height=180,
            placeholder="Paste or type email content …",
            help="Paste the full email body. Max 5000 characters.",
        )
        char_count = len(email_text)
        st.caption(f"Characters: **{char_count}** / 5000")

    with col_meta:
        st.markdown("**Threshold in use:**")
        st.metric("Spam threshold", f"{threshold:.2f}")
        st.markdown("**Interpretation:**")
        st.caption(
            "Probability ≥ threshold → **Spam**\n\n"
            "Probability < threshold → **Ham**"
        )

    submit_col, _ = st.columns([1, 3])
    with submit_col:
        predict_btn = st.button("🔍 Classify Email", type="primary", use_container_width=True)

    if predict_btn:
        if not email_text.strip():
            st.warning("⚠️ Please enter some email text before submitting.")
        else:
            with st.spinner("Processing …"):
                time.sleep(0.3)  # slight delay for UX feel
                result = api_post("/predict", {"text": email_text, "threshold": threshold})

            if result:
                st.divider()
                st.subheader("Result")

                is_spam = result["label"] == "Spam"
                res_col1, res_col2, res_col3 = st.columns(3)

                with res_col1:
                    if is_spam:
                        st.error(f"🚨 **{result['label']}**")
                    else:
                        st.success(f"✅ **{result['label']}**")

                with res_col2:
                    st.metric(
                        "Confidence",
                        f"{result['confidence'] * 100:.1f}%",
                        help="How confident the model is in its decision.",
                    )

                with res_col3:
                    st.metric(
                        "Spam Probability",
                        f"{result['spam_probability'] * 100:.1f}%",
                        help="Raw probability of being spam (before threshold).",
                    )

                # Probability gauge bar
                st.markdown("**Spam Probability Gauge:**")
                spam_pct = result["spam_probability"]
                gauge_color = "#e74c3c" if is_spam else "#2ecc71"
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=spam_pct * 100,
                    number={"suffix": "%", "font": {"size": 28}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": gauge_color},
                        "steps": [
                            {"range": [0, threshold * 100], "color": "#d5f5e3"},
                            {"range": [threshold * 100, 100], "color": "#fadbd8"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": threshold * 100,
                        },
                    },
                    title={"text": "Spam Probability (%)"},
                ))
                fig_gauge.update_layout(height=260, margin=dict(t=40, b=20, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

                st.info(
                    f"ℹ️ Threshold set at **{result['threshold_used']:.2f}**. "
                    f"Adjust the slider in the sidebar to change sensitivity."
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VALIDATE
# ══════════════════════════════════════════════════════════════════════════════
with tab_validate:
    st.subheader("Data Validation")
    st.caption(
        "Runs Great-Expectations-style rules on your input before it reaches the model. "
        "Bad input is rejected before it can cause errors."
    )

    val_col1, val_col2 = st.columns([2, 1])
    with val_col1:
        val_text = st.text_area(
            "Email text to validate:",
            height=130,
            placeholder="Enter text to check …",
            key="val_text",
        )
    with val_col2:
        val_email = st.text_input(
            "Sender email (optional):",
            placeholder="sender@example.com",
            help="If provided, the format will be validated.",
        )

    validate_btn = st.button("✅ Run Validation", type="primary")

    if validate_btn:
        with st.spinner("Validating input …"):
            val_result = api_post("/validate", {"text": val_text, "sender_email": val_email})

        if val_result:
            stats = val_result["statistics"]
            passed = val_result["success"]

            st.divider()
            if passed:
                st.success("🎉 **All validation checks passed!** Input is ready for the model.")
            else:
                st.error("❌ **Validation failed.** Please fix the issues below.")

            # Stats metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Checks", stats["evaluated_expectations"])
            m2.metric("✅ Passed", stats["successful_expectations"])
            m3.metric("❌ Failed", stats["unsuccessful_expectations"])

            # Detailed results table
            st.markdown("**Expectation Results:**")
            rows = []
            for r in val_result["results"]:
                rows.append({
                    "Expectation": r["expectation"],
                    "Status": "✅ Pass" if r["passed"] else "❌ Fail",
                    "Observed": r["observed_value"],
                    "Expected": r["expected"],
                })
            df_val = pd.DataFrame(rows)

            def highlight_status(val):
                if "Fail" in str(val):
                    return "background-color: #fadbd8; color: #922b21"
                elif "Pass" in str(val):
                    return "background-color: #d5f5e3; color: #1e8449"
                return ""

            st.dataframe(
                df_val.style.applymap(highlight_status, subset=["Status"]),
                use_container_width=True,
                hide_index=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SHAP BEESWARM
# ══════════════════════════════════════════════════════════════════════════════
with tab_shap:
    st.subheader("🐝 SHAP Feature Explanation — Beeswarm Plot")
    st.caption(
        "Each dot represents a word/phrase (feature) from your email. "
        "**Positive values** push toward Spam; **negative values** push toward Ham. "
        "Hover over dots to see feature details."
    )

    shap_text = st.text_area(
        "Email to explain:",
        height=130,
        placeholder="Enter email text to see which words drove the prediction …",
        key="shap_text",
    )
    explain_btn = st.button("🐝 Generate SHAP Explanation", type="primary")

    if explain_btn:
        if not shap_text.strip():
            st.warning("⚠️ Please enter some text to explain.")
        else:
            with st.spinner("Computing feature contributions …"):
                explain_result = api_post("/explain", {"text": shap_text, "threshold": threshold})

            if explain_result:
                features = explain_result["top_features"]
                spam_prob = explain_result["spam_probability"]

                st.metric(
                    "Spam Probability",
                    f"{spam_prob * 100:.1f}%",
                    help="Overall prediction for this email.",
                )

                if not features:
                    st.warning("No recognizable features found in the input. "
                               "Try a longer or more descriptive text.")
                else:
                    df_shap = pd.DataFrame(features)

                    # ── Beeswarm Plot ──────────────────────────────────────
                    # Add jitter for beeswarm effect
                    import numpy as np
                    np.random.seed(42)
                    df_shap["jitter"] = np.random.uniform(-0.35, 0.35, len(df_shap))
                    df_shap["color"] = df_shap["shap_approx"].apply(
                        lambda v: "#e74c3c" if v > 0 else "#2980b9"
                    )
                    df_shap["direction"] = df_shap["shap_approx"].apply(
                        lambda v: "→ Spam" if v > 0 else "→ Ham"
                    )
                    df_shap["abs_shap"] = df_shap["shap_approx"].abs()
                    df_shap = df_shap.sort_values("shap_approx")

                    fig_bee = go.Figure()

                    for _, row in df_shap.iterrows():
                        fig_bee.add_trace(go.Scatter(
                            x=[row["shap_approx"]],
                            y=[row["jitter"]],
                            mode="markers",
                            marker=dict(
                                size=max(8, min(22, row["abs_shap"] * 120 + 8)),
                                color=row["color"],
                                opacity=0.8,
                                line=dict(color="white", width=1),
                            ),
                            name=row["feature"],
                            hovertemplate=(
                                f"<b>{row['feature']}</b><br>"
                                f"SHAP ≈ {row['shap_approx']:+.4f}<br>"
                                f"TF-IDF: {row['tfidf_value']:.4f}<br>"
                                f"Coefficient: {row['coefficient']:+.4f}<br>"
                                f"Direction: {row['direction']}<extra></extra>"
                            ),
                            showlegend=False,
                        ))

                    # Add feature labels for top contributors
                    top_labels = df_shap.nlargest(5, "abs_shap")
                    for _, row in top_labels.iterrows():
                        fig_bee.add_annotation(
                            x=row["shap_approx"],
                            y=row["jitter"],
                            text=f"  {row['feature']}",
                            showarrow=False,
                            font=dict(size=10, color="#2c3e50"),
                            xanchor="left" if row["shap_approx"] > 0 else "right",
                        )

                    # Reference line at 0
                    fig_bee.add_vline(x=0, line_width=2, line_dash="solid", line_color="#7f8c8d")

                    fig_bee.update_layout(
                        title=dict(
                            text="SHAP Beeswarm: Feature Contributions to Spam Score",
                            font=dict(size=15),
                        ),
                        xaxis=dict(
                            title="SHAP Value (impact on spam probability)",
                            zeroline=False,
                            gridcolor="#ecf0f1",
                        ),
                        yaxis=dict(
                            title="",
                            showticklabels=False,
                            zeroline=False,
                            range=[-1, 1],
                        ),
                        plot_bgcolor="white",
                        height=420,
                        margin=dict(l=40, r=40, t=60, b=60),
                        annotations=[
                            dict(
                                x=-0.02, y=-0.85, xref="paper", yref="paper",
                                text="◀  Ham (Not Spam)",
                                showarrow=False,
                                font=dict(color="#2980b9", size=12),
                                xanchor="right",
                            ),
                            dict(
                                x=1.02, y=-0.85, xref="paper", yref="paper",
                                text="Spam  ▶",
                                showarrow=False,
                                font=dict(color="#e74c3c", size=12),
                                xanchor="left",
                            ),
                        ],
                    )

                    st.plotly_chart(fig_bee, use_container_width=True)

                    # ── Bar chart (sorted) ────────────────────────────────
                    st.markdown("**Top Feature Contributions (sorted):**")
                    df_bar = df_shap.sort_values("shap_approx")
                    fig_bar = px.bar(
                        df_bar,
                        x="shap_approx",
                        y="feature",
                        orientation="h",
                        color="shap_approx",
                        color_continuous_scale=["#2980b9", "#ecf0f1", "#e74c3c"],
                        color_continuous_midpoint=0,
                        labels={"shap_approx": "SHAP Value", "feature": "Feature"},
                        title="Feature Impact on Spam Classification",
                        height=400,
                    )
                    fig_bar.update_layout(
                        coloraxis_showscale=False,
                        plot_bgcolor="white",
                        margin=dict(l=10, r=10, t=40, b=20),
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                    # Raw table
                    with st.expander("📋 Raw SHAP Data"):
                        st.dataframe(
                            df_shap[["feature", "tfidf_value", "coefficient", "shap_approx", "direction"]]
                            .sort_values("shap_approx", ascending=False)
                            .reset_index(drop=True),
                            use_container_width=True,
                        )

                    st.caption(
                        "**How to read this:** Each dot/bar is a word or phrase found in your email. "
                        "Red → pushes toward Spam. Blue → pushes toward Ham. "
                        "Larger dots = stronger impact. "
                        "SHAP ≈ TF-IDF weight × logistic regression coefficient."
                    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SAMPLE DATA
# ══════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.subheader("📊 Training Sample Data")
    st.caption("A preview of the labelled examples used to train the model.")

    if st.button("🔄 Load Sample Data"):
        with st.spinner("Fetching data from API …"):
            data_result = api_get("/data")

        if data_result:
            df_data = pd.DataFrame(data_result["data"])
            st.metric("Total Samples", data_result["total_samples"])

            # Distribution chart
            counts = df_data["label"].value_counts().reset_index()
            counts.columns = ["label", "count"]
            fig_dist = px.pie(
                counts,
                names="label",
                values="count",
                color="label",
                color_discrete_map={"spam": "#e74c3c", "ham": "#2ecc71"},
                title="Label Distribution",
                hole=0.4,
            )
            fig_dist.update_layout(height=280, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_dist, use_container_width=True)

            # Table
            def color_label(val):
                return "color: #922b21; font-weight: bold" if val == "spam" \
                    else "color: #1e8449; font-weight: bold"

            st.dataframe(
                df_data[["label", "text"]].style.applymap(color_label, subset=["label"]),
                use_container_width=True,
                hide_index=True,
                height=350,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — DATA CONTRACT
# ══════════════════════════════════════════════════════════════════════════════
with tab_contract:
    st.subheader("📄 API Data Contract (OpenAPI Schema)")
    st.caption(
        "The OpenAPI schema is the **data contract** — it defines every endpoint, "
        "what inputs it expects, and what outputs it returns. "
        "Anyone integrating with this API can rely on this contract."
    )

    st.markdown("""
    **Why is a data contract important?**
    - 🤝 **Agreement**: Consumers know exactly what to send and what to expect back.
    - 🔒 **Stability**: Changes to the API are versioned and documented.
    - 🧪 **Testability**: Auto-generated docs let you test endpoints directly.
    - 🔗 **Integration**: Other services can generate client code from the schema.
    """)

    if st.button("📥 Fetch Live Schema from API"):
        with st.spinner("Loading OpenAPI schema …"):
            schema = api_get("/openapi.json")

        if schema:
            st.success("✅ Schema loaded successfully!")

            # Show endpoints summary
            st.markdown("**Endpoints defined in the contract:**")
            paths = schema.get("paths", {})
            rows = []
            for path, methods in paths.items():
                for method, info in methods.items():
                    rows.append({
                        "Method": method.upper(),
                        "Endpoint": path,
                        "Summary": info.get("summary", "—"),
                        "Tags": ", ".join(info.get("tags", [])),
                    })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Raw JSON viewer
            with st.expander("🔍 Full Raw Schema (JSON)"):
                st.json(schema)

            # Download button
            st.download_button(
                label="⬇️ Download openapi_schema.json",
                data=json.dumps(schema, indent=2),
                file_name="openapi_schema.json",
                mime="application/json",
            )

    st.divider()
    st.markdown("**To export the schema manually, run in your terminal:**")
    st.code("curl http://localhost:8000/openapi.json > openapi_schema.json", language="bash")
    st.markdown("Or open in browser: `http://localhost:8000/openapi.json`")
    st.markdown("Interactive docs (Swagger UI): `http://localhost:8000/docs`")