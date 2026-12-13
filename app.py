import html
import json
import os
import streamlit as st

from consentlens.core import (
    ConsentLensError,
    get_active_model,
    get_active_provider,
    answer_followup,
    compare_policy_reports,
    extract_pdf,
    extract_url,
    run_ai_quick_analysis,
    run_policy_workflow,
    run_quick_scan,
    test_ai_connection,
)

st.set_page_config(
    page_title="ConsentLens | Privacy Intelligence",
    page_icon="🛡️",
    layout="wide",
)

# Streamlit Community Cloud secrets are read at runtime and never hard-coded.
# Environment variables can also be used for local development.
try:
    for _secret_name in ("GEMINI_API_KEY", "GEMINI_MODEL", "CONSENTLENS_AI_PROVIDER"):
        _secret_value = st.secrets.get(_secret_name)
        if _secret_value:
            os.environ[_secret_name] = str(_secret_value)
except Exception:
    # A missing local secrets.toml is normal when using local Ollama.
    pass

st.markdown(
    """
    <style>
    /* ConsentLens visual system */
    :root {
        --cl-navy: #14243b;
        --cl-navy-2: #1d3554;
        --cl-teal: #087e78;
        --cl-teal-soft: #eaf6f4;
        --cl-ink: #1c2b3d;
        --cl-muted: #64748b;
        --cl-border: #e2e8f0;
        --cl-bg: #f4f7fb;
        --cl-white: #ffffff;
    }

    .stApp {
        background: var(--cl-bg);
        color: var(--cl-ink);
    }
    .block-container {
        max-width: 1360px;
        padding-top: 1.15rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 {
        color: var(--cl-navy);
        letter-spacing: -0.025em;
    }
    h1 { font-weight: 750; }
    h2 { font-weight: 700; }
    h3 { font-weight: 650; }

    /* Top brand bar and hero */
    .cl-brandbar {
        display: flex;
        align-items: center;
        gap: 13px;
        padding: 8px 2px 18px;
        margin-bottom: 14px;
        border-bottom: 1px solid var(--cl-border);
    }
    .cl-brand-icon {
        width: 44px;
        height: 44px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 13px;
        color: white;
        background: linear-gradient(135deg, var(--cl-navy), var(--cl-teal));
        font-size: 16px;
        font-weight: 800;
        letter-spacing: -1px;
        box-shadow: 0 5px 14px rgba(20, 36, 59, .16);
    }
    .cl-brand-name {
        color: var(--cl-navy);
        font-size: 1.18rem;
        line-height: 1.2;
        font-weight: 800;
    }
    .cl-brand-tagline {
        color: var(--cl-muted);
        font-size: .78rem;
        margin-top: 3px;
    }
    .cl-brand-pill {
        margin-left: auto;
        border: 1px solid #cde7e2;
        background: var(--cl-teal-soft);
        color: #08665f;
        border-radius: 999px;
        padding: 7px 11px;
        font-size: .68rem;
        font-weight: 750;
        letter-spacing: .07em;
        white-space: nowrap;
    }
    .cl-hero {
        background: linear-gradient(118deg, #14243b 0%, #1b3c58 58%, #087e78 125%);
        color: white;
        padding: 27px 30px;
        border-radius: 19px;
        margin: 5px 0 20px;
        box-shadow: 0 12px 28px rgba(20, 36, 59, .12);
    }
    .cl-hero-kicker {
        color: #a9e4dc;
        font-size: .72rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: 9px;
    }
    .cl-hero h1 {
        color: white !important;
        font-size: clamp(1.75rem, 3vw, 2.55rem);
        line-height: 1.12;
        margin: 0 0 10px 0;
    }
    .cl-hero p {
        color: #e1ebf3;
        font-size: .98rem;
        line-height: 1.6;
        max-width: 790px;
        margin: 0;
    }
    .cl-hero-foot {
        color: #b9d5dc;
        font-size: .75rem;
        margin-top: 17px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--cl-border);
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--cl-navy);
    }

    /* Metrics and content surfaces */
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--cl-border);
        padding: 15px 16px;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(20, 36, 59, .035);
        min-height: 100px;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--cl-muted);
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: var(--cl-navy);
        font-weight: 750;
    }
    div[data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--cl-border);
        border-radius: 13px;
        overflow: hidden;
        margin-bottom: 10px;
    }
    div[data-testid="stExpander"] summary {
        font-weight: 650;
        color: var(--cl-navy);
    }
    div[data-testid="stTabs"] button[role="tab"] {
        color: #526276;
        font-weight: 600;
        padding: 10px 13px;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: var(--cl-teal);
        border-bottom-color: var(--cl-teal);
    }

    /* Evidence cards: quotations remain verbatim */
    .cl-evidence-card {
        background: #f0f6ff;
        border: 1px solid #dce9fa;
        border-left: 4px solid #3976bd;
        border-radius: 11px;
        padding: 14px 16px;
        margin: 9px 0 12px;
    }
    .cl-evidence-label {
        color: #496b91;
        font-size: .69rem;
        font-weight: 750;
        letter-spacing: .07em;
        text-transform: uppercase;
        margin-bottom: 7px;
    }
    .cl-evidence-quote {
        color: #183b63;
        font-size: .93rem;
        line-height: 1.65;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
        margin: 0;
    }
    .cl-section-note {
        color: var(--cl-muted);
        font-size: .83rem;
    }
    .agent-step {
        padding: 13px 15px;
        border: 1px solid var(--cl-border);
        background: white;
        border-radius: 12px;
        margin-bottom: 9px;
        box-shadow: 0 2px 7px rgba(20, 36, 59, .03);
    }
    .small-note { color: var(--cl-muted); font-size: 0.88rem; }

    /* Inputs and actions */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button {
        background: var(--cl-navy);
        color: white;
        border: 1px solid var(--cl-navy);
        border-radius: 10px;
        min-height: 2.65rem;
        font-weight: 650;
        transition: all .15s ease;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button:hover {
        background: var(--cl-teal);
        border-color: var(--cl-teal);
        color: white;
    }
    div.stButton > button:not([kind="primary"]) {
        border-radius: 10px;
        border-color: #d5dee8;
        font-weight: 600;
    }
    div[data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #a9bdcf;
        border-radius: 13px;
        padding: 8px;
    }
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextInput"] input {
        border-radius: 10px;
        border-color: #d8e1eb;
        background: white;
    }
    div[data-testid="stAlert"] {
        border-radius: 11px;
    }
    hr {
        border-color: var(--cl-border);
    }

    @media (max-width: 700px) {
        .block-container { padding: .8rem .8rem 2rem; }
        .cl-hero { padding: 21px 19px; border-radius: 15px; }
        .cl-brand-pill { display: none; }
        div[data-testid="stMetric"] { padding: 10px; min-height: 85px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PRIORITIES = [
    "Location privacy",
    "Third-party data sharing",
    "Targeted advertising",
    "Photographs and uploaded content",
    "AI training and profiling",
    "Data retention",
    "Account deletion",
    "Sensitive personal information",
    "Control over personal data",
]

for key, default in {
    "policy_text": "",
    "policy_source": "",
    "analysis_report": None,
    "analysis_policy": "",
    "analysis_priorities": [],
    "analysis_context": "",
    "chat_history": [],
    "comparison_report": None,
    "gemini_data_notice_ack": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _markdown_report(report: dict) -> str:
    lines = [
        f"# ConsentLens Assessment: {report.get('application', 'Application')}",
        "",
        f"- **Analysis mode:** {report.get('analysis_mode', 'Unknown')}",
        f"- **Policy type:** {report.get('policy_type', 'Not classified')}",
        f"- **Model:** {report.get('model', 'Not applicable')}",
        f"- **Analysis time:** {report.get('analysis_seconds', 'N/A')} seconds",
        f"- **Policy characters:** {report.get('policy_characters_processed', 0):,}",
        "",
        "## Executive summary",
        report.get("executive_summary", "No summary available."),
        "",
        "## Analysis scope",
        report.get("analysis_scope_note", "Quick Scan uses deterministic keyword screening."),
        "",
        "## Evidence method",
        report.get("evidence_method", "Quick Scan retains source quotations from the supplied text."),
        report.get("evidence_verification_scope", ""),
        "",
        "## Screening results",
    ]
    for item in report.get("scan_findings", []):
        lines.append(f"### {item.get('category')} — {item.get('status')}")
        for quote in item.get("evidence", []):
            lines.append(f"> {quote}")
        lines.append(item.get("interpretation", ""))
        lines.append("")
    for key, heading in [
        ("data_practices", "Data collection and use"),
        ("sharing_practices", "Third-party sharing"),
        ("rights_retention_security", "Rights, retention and security"),
        ("content_licences", "Uploaded-content licences"),
    ]:
        lines.extend(["## " + heading, ""])
        findings = report.get(key, [])
        if not findings:
            lines.extend(["No source-linked AI interpretations in this category.", ""])
        for item in findings:
            lines.append(f"### {item.get('topic', 'Finding')} ({item.get('clause_id', '')})")
            lines.append(item.get("claim", ""))
            if item.get("purpose"):
                lines.append(f"**Purpose cue in source:** {item['purpose']}")
                lines.append(f"**Source passage supporting the interpretation:** {item.get('purpose_quote', '')}")
            if item.get("quote"):
                lines.append(f"> {item['quote']}")
            lines.append("")
    lines.extend(["## Privacy review flags", ""])
    for item in report.get("privacy_review_flags", []):
        lines.append(
            f"- **{item.get('priority')} — {item.get('topic')}:** "
            f"{item.get('claim')} Evidence: “{item.get('evidence')}”"
        )
    lines.extend(["", "## Potential omissions and ambiguities", ""])
    for item in report.get("policy_gaps", []):
        lines.append(f"- **{item.get('topic')}:** {item.get('finding')}")
        lines.append(f"  - Question to ask: {item.get('question_to_ask')}")
    lines.extend(["", "## Limitations", ""])
    for item in report.get("limitations", []):
        lines.append(f"- {item}")
    lines.extend([
        "",
        "---",
        "ConsentLens is decision-support software, not legal advice. "
        "Users remain responsible for their own consent decisions.",
    ])
    return "\n".join(lines)


def _evidence_card(quote: str, label: str = "Original policy evidence") -> None:
    """Render an evidence quotation without altering its source wording."""
    if not quote:
        return
    safe_label = html.escape(str(label))
    safe_quote = html.escape(str(quote))
    st.markdown(
        f"""
        <div class="cl-evidence-card">
            <div class="cl-evidence-label">{safe_label}</div>
            <p class="cl-evidence-quote">{safe_quote}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="cl-brandbar">
        <div class="cl-brand-icon">CL</div>
        <div>
            <div class="cl-brand-name">ConsentLens</div>
            <div class="cl-brand-tagline">Privacy intelligence · Evidence-grounded policy analysis</div>
        </div>
        <div class="cl-brand-pill">AGENTIC PRIVACY ADVISOR</div>
    </div>
    <section class="cl-hero">
        <div class="cl-hero-kicker">Understand your digital agreements</div>
        <h1>Understand Before You Agree.</h1>
        <p>
            Analyse privacy policies and terms of service with evidence-grounded AI.
            See what information is collected, how it may be used or shared,
            and which questions deserve your attention.
        </p>
        <div class="cl-hero-foot">Your policy. Your evidence. Your decision.</div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.info(
    "ConsentLens distinguishes source quotations from AI interpretation. "
    "A detected provision is not automatically a legal violation or proof of harm. "
    "Category support checks are conservative rule-based filters, not formal legal or semantic proof."
)
if get_active_provider() == "gemini":
    st.info(
        "Cloud AI privacy notice: selected policy passages and follow-up context are sent "
        "to Google Gemini for processing. Quick Scan does not send policy text to Gemini."
    )
    st.warning(
        "If your Gemini API project uses the unpaid/free tier, Google may use submitted "
        "prompts and responses to improve its products, and human reviewers may process them. "
        "Do not submit sensitive, personal or confidential information. Paid API services "
        "have different data terms; check your project's service status."
    )
else:
    st.info(
        "Local AI mode: model requests are processed by Ollama on this computer. "
        "Configure GEMINI_API_KEY to enable cloud inference for Streamlit deployment."
    )

with st.sidebar:
    st.markdown(
        """
        <div class="cl-brandbar" style="border-bottom:0; padding:4px 0 12px;">
            <div class="cl-brand-icon" style="width:38px;height:38px;">CL</div>
            <div>
                <div class="cl-brand-name" style="font-size:1rem;">Your privacy profile</div>
                <div class="cl-brand-tagline">Personalise your policy review</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    priorities = st.multiselect(
        "What matters most to you?",
        PRIORITIES,
        default=["Location privacy", "Third-party data sharing", "Data retention"],
    )
    user_context = st.text_area(
        "Additional context (optional)",
        placeholder="Example: I do not want uploaded photos used for AI training.",
        height=100,
    )
    st.divider()
    st.subheader("AI provider")
    st.write(f"Provider: `{get_active_provider().title()}`")
    st.write(f"Model: `{get_active_model()}`")
    st.caption("Quick Scan does not call an AI model.")
    if st.button("Test AI connection", use_container_width=True):
        ok, message = test_ai_connection()
        if ok:
            st.success(message)
        else:
            st.error(message)
    if get_active_provider() == "gemini":
        st.caption("Selected policy excerpts are processed through the Gemini API.")
    else:
        st.caption("AI requests are processed by your local Ollama installation.")

st.header("1. Provide the policy")
source_type = st.radio(
    "Choose a policy source",
    ["Paste text", "Upload PDF", "Policy URL"],
    horizontal=True,
)

if source_type == "Paste text":
    pasted = st.text_area(
        "Paste the privacy policy or terms of service",
        height=230,
        placeholder="Paste the original policy text here...",
        key="pasted_policy",
    )
    if pasted.strip():
        st.session_state["policy_text"] = pasted
        st.session_state["policy_source"] = "Pasted text"

elif source_type == "Upload PDF":
    uploaded = st.file_uploader(
        "Upload a text-based PDF",
        type=["pdf"],
        key="policy_pdf",
    )
    if uploaded is not None:
        try:
            extracted = extract_pdf(uploaded.getvalue())
            if extracted.strip():
                st.session_state["policy_text"] = extracted
                st.session_state["policy_source"] = uploaded.name
                st.success(f"Extracted {len(extracted):,} characters from {uploaded.name}.")
            else:
                st.warning(
                    "No selectable text was found. The PDF may be scanned. "
                    "OCR is not included in this lightweight version."
                )
        except Exception as exc:
            st.error(f"PDF extraction failed: {exc}")

else:
    url = st.text_input(
        "Public policy URL",
        placeholder="https://example.com/privacy",
        key="policy_url",
    )
    if st.button("Fetch policy from URL"):
        if not url.strip():
            st.warning("Enter a URL first.")
        else:
            with st.spinner("Retrieving the public policy page..."):
                try:
                    extracted = extract_url(url.strip())
                    if extracted.strip():
                        st.session_state["policy_text"] = extracted
                        st.session_state["policy_source"] = url.strip()
                        st.success(f"Retrieved {len(extracted):,} characters.")
                    else:
                        st.warning(
                            "No readable policy text was extracted. The website "
                            "may use JavaScript or block automated access."
                        )
                except Exception as exc:
                    st.error(str(exc))

policy_text = st.session_state.get("policy_text", "")
if policy_text.strip():
    col1, col2, col3 = st.columns(3)
    col1.metric("Policy characters", f"{len(policy_text):,}")
    col2.metric("Approx. words", f"{len(policy_text.split()):,}")
    col3.metric("Source", st.session_state.get("policy_source", "User supplied")[:28])
    with st.expander("Preview original policy text"):
        st.text(policy_text[:5000])
else:
    st.caption("No policy loaded yet.")

app_name = st.text_input(
    "Application or service name",
    placeholder="Instagram, Facebook, YouTube, TikTok, DemoSocial...",
)

st.header("2. Choose your analysis depth")
mode = st.radio(
    "Analysis mode",
    ["Quick Scan", "AI Quick Analysis", "Full Agentic Analysis"],
    horizontal=True,
    help=(
        "Quick Scan uses Python rules only. AI Quick uses one targeted model request. "
        "Full Agentic Analysis uses up to two targeted batches, semantic guardrails and specialist review."
    ),
)

mode_descriptions = {
    "Quick Scan": (
        "Immediate preliminary screening across the supplied text. "
        "No AI model request is made. Findings are keyword matches, not AI conclusions."
    ),
    "AI Quick Analysis": (
        "One targeted AI request over diverse, actionable passages, followed by "
        "source linking and conservative category-specific support checks."
    ),
    "Full Agentic Analysis": (
        "Up to two targeted evidence batches, evidence-ID auditing, semantic guardrails, "
        "dynamic specialists, privacy review flags and priority matching."
    ),
}
st.caption(mode_descriptions[mode])

if get_active_provider() == "gemini":
    st.checkbox(
        "I understand that selected policy passages and follow-up context will be sent "
        "to Google Gemini. I will use public or fictional policies and avoid sensitive "
        "or confidential information.",
        key="gemini_data_notice_ack",
    )

if st.button(
    "🚀 Analyse policy",
    type="primary",
    use_container_width=True,
):
    if not app_name.strip():
        st.warning("Enter the application or service name.")
    elif not policy_text.strip():
        st.warning("Paste, upload or fetch a policy first.")
    elif (
        get_active_provider() == "gemini"
        and mode != "Quick Scan"
        and not st.session_state.get("gemini_data_notice_ack", False)
    ):
        st.warning("Please acknowledge the Gemini data-processing notice before using AI analysis.")
    else:
        try:
            if mode == "Quick Scan":
                with st.spinner("Scanning policy text..."):
                    report = run_quick_scan(app_name.strip(), policy_text)
            elif mode == "AI Quick Analysis":
                with st.spinner(f"{get_active_model()} is reviewing selected passages..."):
                    report = run_ai_quick_analysis(
                        app_name=app_name.strip(),
                        policy_text=policy_text,
                        priorities=priorities,
                        user_context=user_context,
                    )
            else:
                progress = st.progress(0)
                status = st.empty()

                def on_progress(current: int, total: int, message: str) -> None:
                    progress.progress(min(current / max(total, 1), 1.0))
                    status.info(message)

                with st.spinner(f"Specialist agents are reviewing evidence using {get_active_model()}..."):
                    report = run_policy_workflow(
                        app_name=app_name.strip(),
                        policy_text=policy_text,
                        priorities=priorities,
                        user_context=user_context,
                        progress_callback=on_progress,
                    )
                progress.progress(1.0)
                status.success("Agent workflow completed.")

            st.session_state["analysis_report"] = report
            st.session_state["analysis_policy"] = policy_text
            st.session_state["analysis_priorities"] = priorities
            st.session_state["analysis_context"] = user_context
            st.session_state["chat_history"] = []
            st.session_state["comparison_report"] = None
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            if get_active_provider() == "gemini":
                st.info(
                    "Check GEMINI_API_KEY in Streamlit secrets and verify your "
                    "Google AI Studio API quota. Quick Scan does not require an AI API."
                )
            else:
                st.info(
                    f"Check that Ollama is running and `{get_active_model()}` is installed. "
                    "Quick Scan does not require an AI provider."
                )

report = st.session_state.get("analysis_report")

if report:
    st.divider()
    st.header(f"3. ConsentLens assessment: {report.get('application', 'Application')}")

    if report.get("cache_hit"):
        st.success("Loaded a cached result for this exact policy and analysis configuration.")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Source-linked findings", report.get("source_linked_clause_count", report.get("verified_clause_count", 0)))
    m2.metric("AI explanations", report.get("ai_interpreted_count", 0))
    m3.metric("Review flags", len(report.get("privacy_review_flags", [])))
    m4.metric("Potential gaps", len(report.get("policy_gaps", [])))
    m5.metric("Evidence rejected", report.get("rejected_evidence_count", 0))
    m6.metric("Passages reviewed", report.get("candidate_passages_reviewed", 0))

    st.caption(
        f"Mode: {report.get('analysis_mode')} · "
        f"Policy type: {report.get('policy_type')} · "
        f"Analysis time: {report.get('analysis_seconds')} seconds"
    )
    if report.get("analysis_scope_note"):
        st.info(report["analysis_scope_note"])
    if report.get("evidence_method"):
        st.caption("Evidence method: " + report["evidence_method"])
    if report.get("semantic_validation_scope"):
        st.caption("Validation scope: " + report["semantic_validation_scope"])
    if report.get("analysis_mode") != "Quick Scan":
        if report.get("verified_clause_count", 0) == 0:
            st.warning(
                "The AI review did not produce any findings linked to an accepted source passage. "
                "This is not proof that the policy contains no relevant practices. "
                "Use the original source passages and screening results as preliminary evidence."
            )
        elif report.get("ai_interpreted_count", 0) > 0:
            st.success(
                f"{report.get('source_linked_clause_count', report.get('verified_clause_count'))} source passages passed the category support checks; {report.get('ai_interpreted_count')} also received a grounded AI explanation."
            )
        else:
            st.warning(
                "Source passages passed deterministic support checks, but the AI model did not return an explanation that passed the grounding check. The report uses rule-based descriptions and shows the original wording."
            )

    st.subheader("Executive summary")
    st.write(report.get("executive_summary", "No summary available."))

    scorecard = report.get("scorecard", {})
    st.subheader("Privacy topic coverage")
    st.caption(scorecard.get("note", "Coverage indicators are not a risk score."))
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Topics screened", scorecard.get("categories_screened", 0))
    sc2.metric("Mentions detected", scorecard.get("categories_with_mentions", 0))
    sc3.metric("Not detected", scorecard.get("categories_not_detected", 0))

    tabs = st.tabs([
        "Quick findings",
        "Data practices",
        "Data sharing",
        "Rights & content",
        "Risks & gaps",
        "My priorities",
        "Decision Coach",
        "Agent activity",
    ])

    with tabs[0]:
        for item in report.get("scan_findings", []):
            with st.expander(
                f"{item.get('category')} · {item.get('status')}",
                expanded=item.get("status") == "Mention detected",
            ):
                if item.get("evidence"):
                    for quote in item["evidence"]:
                        _evidence_card(quote)
                else:
                    st.caption("No matching phrase was detected in the supplied text.")
                st.caption(item.get("interpretation", ""))

    with tabs[1]:
        findings = report.get("data_practices", [])
        if not findings:
            st.info(
                "No source-linked AI interpretations of data collection or data use are available "
                "in this analysis mode. Use AI Quick Analysis or Full Agentic Analysis."
            )
        for item in findings:
            with st.expander(f"{item.get('topic', 'Data practice')} · {item.get('clause_id', '')}"):
                st.write(item.get("claim", ""))
                if item.get("ai_interpretation"):
                    st.caption("AI explanation: " + item["ai_interpretation"])
                else:
                    st.caption("Rule-supported source finding; no grounded AI explanation was returned for this passage.")
                if item.get("data_types"):
                    st.write("**Data types:** " + ", ".join(item["data_types"]))
                if item.get("purpose"):
                    st.write("**Purpose cue in source:** " + item["purpose"])
                    st.caption("Source passage supporting this interpretation (review the wording): " + item.get("purpose_quote", ""))
                else:
                    st.warning("No separate source passage was linked to a stated purpose.")
                _evidence_card(item.get("quote", ""))
                st.caption(item.get("audit_note", ""))

    with tabs[2]:
        findings = report.get("sharing_practices", [])
        if not findings:
            st.info("No source-linked AI interpretation of a third-party sharing clause is available in this report.")
        for item in findings:
            with st.expander(f"{item.get('topic', 'Sharing practice')} · {item.get('clause_id', '')}"):
                st.write(item.get("claim", ""))
                if item.get("ai_interpretation"):
                    st.caption("AI explanation: " + item["ai_interpretation"])
                if item.get("recipient"):
                    st.write("**Recipient:** " + item["recipient"])
                if item.get("purpose"):
                    st.write("**Sharing purpose:** " + item["purpose"])
                _evidence_card(item.get("quote", ""))

    with tabs[3]:
        for heading, key in [
            ("User rights, retention and security", "rights_retention_security"),
            ("Uploaded-content licences", "content_licences"),
        ]:
            st.subheader(heading)
            findings = report.get(key, [])
            if not findings:
                st.info("No source-linked AI interpretations in this category.")
            for item in findings:
                with st.expander(f"{item.get('topic', heading)} · {item.get('clause_id', '')}"):
                    st.write(item.get("claim", ""))
                    if item.get("ai_interpretation"):
                        st.caption("AI explanation: " + item["ai_interpretation"])
                    _evidence_card(item.get("quote", ""))

    with tabs[4]:
        st.subheader("Privacy review flags")
        st.caption(
            "These are explainable review priorities, not legal conclusions or "
            "validated measures of actual harm."
        )
        risks = report.get("privacy_review_flags", [])
        if not risks:
            st.info("No review flags were generated. This does not mean the policy is risk-free.")
        for item in risks:
            with st.expander(f"{item.get('priority')} · {item.get('topic', 'Provision')}"):
                st.write(item.get("claim", ""))
                st.write("**Why flagged:** " + ", ".join(item.get("review_reasons", [])))
                _evidence_card(item.get("evidence", ""))
                st.caption(item.get("qualification", ""))

        st.subheader("Potential omissions and ambiguities")
        gaps = report.get("policy_gaps", [])
        if not gaps:
            st.info("No gaps were flagged by the current screening rules.")
        for gap in gaps:
            with st.expander(gap.get("topic", "Potential gap"), expanded=True):
                st.warning(gap.get("finding", ""))
                st.write("**Question to ask:** " + gap.get("question_to_ask", ""))
                st.caption(gap.get("status", ""))

    with tabs[5]:
        matches = report.get("user_priority_matches", [])
        if not matches:
            st.info(
                "Priority matching is available in AI Quick Analysis and Full Agentic Analysis."
            )
        for match in matches:
            with st.expander(match.get("priority", "Priority"), expanded=True):
                st.write(match.get("message", ""))
                for finding in match.get("findings", []):
                    claim = (
                        finding.get("claim") or finding.get("finding")
                        or finding.get("topic") or finding.get("priority")
                    )
                    if claim:
                        st.write("• " + str(claim))
                    quote = finding.get("quote") or finding.get("evidence")
                    if quote:
                        _evidence_card(quote)

        st.divider()
        st.subheader("Your consent decision")
        st.caption(
            "ConsentLens does not click Accept, change settings or make the "
            "decision on your behalf."
        )
        decision = st.radio(
            "Where are you currently?",
            [
                "I need more information",
                "I am comfortable with the identified provisions",
                "I am uncomfortable with some provisions",
                "I have decided not to accept",
            ],
            key="user_consent_position",
        )
        st.write("Current position: **" + decision + "**")

    with tabs[6]:
        st.write(
            "Ask about a clause, a data practice, a recipient or a privacy concern. "
            "The coach retrieves relevant wording from the extracted findings and "
            "the original supplied policy."
        )
        for message in st.session_state["chat_history"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Example: Does this policy say my location is shared with advertisers?"
        )
        if question:
            if (
                get_active_provider() == "gemini"
                and not st.session_state.get("gemini_data_notice_ack", False)
            ):
                st.warning("Please acknowledge the Gemini data-processing notice before using Decision Coach.")
            else:
                st.session_state["chat_history"].append({
                    "role": "user",
                    "content": question,
                })
                try:
                    with st.spinner("Decision Coach is retrieving relevant policy wording..."):
                        answer = answer_followup(
                            question=question,
                            report=report,
                            policy_text=st.session_state["analysis_policy"],
                            priorities=st.session_state["analysis_priorities"],
                            user_context=st.session_state["analysis_context"],
                            chat_history=st.session_state["chat_history"][:-1],
                        )
                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": answer,
                    })
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not answer this question: {exc}")

    with tabs[7]:
        for step in report.get("agent_trace", []):
            st.markdown(
                f"""
                <div class="agent-step">
                    <b>{step.get('agent', 'Agent')}</b><br>
                    {step.get('action', '')}<br>
                    <small>{step.get('details', '')}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    export_report = {
        **report,
        "source": st.session_state.get("policy_source", "User supplied"),
        "user_priorities": st.session_state.get("analysis_priorities", []),
        "user_consent_position": st.session_state.get(
            "user_consent_position", "Not recorded"
        ),
    }
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download report (JSON)",
        data=json.dumps(export_report, ensure_ascii=False, indent=2),
        file_name="ConsentLens_Assessment.json",
        mime="application/json",
        use_container_width=True,
    )
    c2.download_button(
        "Download readable report (Markdown)",
        data=_markdown_report(report),
        file_name="ConsentLens_Assessment.md",
        mime="text/markdown",
        use_container_width=True,
    )

    with st.expander("Compare this policy with another application"):
        st.caption(
            "Comparison uses the same deterministic topic scanner on both supplied texts. "
            "It compares mentions, not legal quality or overall safety."
        )
        second_name = st.text_input(
            "Second application name",
            placeholder="e.g. TikTok",
            key="compare_app_name",
        )
        second_policy = st.text_area(
            "Paste the second policy text",
            height=180,
            placeholder="Paste the second application's privacy policy here...",
            key="compare_policy_text",
        )
        if st.button("Compare policy topics", key="compare_policy_button"):
            if not second_name.strip() or not second_policy.strip():
                st.warning("Enter the second application name and policy text.")
            else:
                first_scan = run_quick_scan(
                    report.get("application", "First application"),
                    st.session_state["analysis_policy"],
                )
                second_scan = run_quick_scan(second_name.strip(), second_policy)
                st.session_state["comparison_report"] = compare_policy_reports(
                    report.get("application", "First application"),
                    first_scan,
                    second_name.strip(),
                    second_scan,
                )
        comparison = st.session_state.get("comparison_report")
        if comparison:
            st.write(comparison["note"])
            st.dataframe(comparison["rows"], use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "ConsentLens · Evidence-linked privacy decision support. "
    "Not legal advice. Users remain in control of consent decisions."
)