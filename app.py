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
    page_title="ConsentLens 2.3 | Agentic Policy Advisor",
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
    .stApp { background: #f5f7fb; }
    .block-container { max-width: 1280px; padding-top: 1.4rem; }
    h1 { color: #153c67; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e2e8f0;
        padding: 12px; border-radius: 12px;
    }
    div.stButton > button[kind="primary"] {
        background: #173b68; color: white; border-radius: 9px;
    }
    .agent-step {
        padding: 10px 12px; border: 1px solid #e1e7ef;
        background: white; border-radius: 9px; margin-bottom: 7px;
    }
    .small-note { color: #64748b; font-size: 0.88rem; }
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


st.title("🛡️ ConsentLens 2.3")
st.subheader("Understand Before You Agree.")
st.caption(
    "Evidence-grounded AI policy intelligence. Understand what a policy says, "
    "what remains unclear, and which questions to ask before consenting."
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
    st.header("Your privacy profile")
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
                        st.info(quote)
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
                st.info(item.get("quote", ""))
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
                st.info(item.get("quote", ""))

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
                    st.info(item.get("quote", ""))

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
                st.info(item.get("evidence", ""))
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
                        st.info(quote)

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
