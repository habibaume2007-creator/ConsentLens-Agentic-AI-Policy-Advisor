# ConsentLens 2.3 — Agentic AI Policy Advisor

ConsentLens helps users understand privacy policies and terms of service through source-linked analysis, specialist review, policy-gap screening and follow-up questions.

## What's changed in this cloud-ready version

- Gemini API is used automatically when `GEMINI_API_KEY` is configured.
- The default Gemini model is `gemini-3.5-flash-lite`.
- Local Ollama remains available as a development fallback when no Gemini key is configured.
- Existing policy extraction, evidence-ID linking, source quotation checks, deterministic specialist agents, risk flags, policy-gap checks, priority matching, comparison and Decision Coach are retained.
- The application does not require an Ollama installation on Streamlit Community Cloud.
- API keys are read from environment variables or Streamlit secrets; they are not stored in source code.

## AI and privacy behaviour

- **Quick Scan:** deterministic Python screening. It does not call Gemini or Ollama.
- **AI Quick Analysis:** sends a limited set of selected policy passages to the configured model.
- **Full Agentic Analysis:** sends up to two bounded batches of selected policy passages to the configured model. Python performs evidence linking and specialist screening.
- **Decision Coach:** sends the user's question, selected/retrieved policy evidence and limited chat context to the configured model.
- When Gemini is active, these selected passages and follow-up context are sent to Google for processing. The app displays a notice and requires user acknowledgement before AI analysis and Decision Coach use.
- Google's unpaid/free Gemini API tier may use prompts and responses to improve Google products and may involve human review. Do not submit personal, sensitive or confidential information through unpaid services. Paid API services have different data terms; verify the actual billing/service status of the API project before use.
- When local Ollama is active, model inference runs through the local Ollama service.
- Source quotations are checked against the supplied text. This does not prove that a company's real-world conduct matches its policy.
- Findings and gaps are decision-support indicators, not legal advice or definitive risk scores.

## Deploy to Streamlit Community Cloud

### 1. Create a Gemini API key

Create a key in [Google AI Studio](https://aistudio.google.com/app/apikey).

Keep the key private. Do not paste it into `app.py`, commit it to GitHub, or share it in screenshots.

### 2. Push this folder to GitHub

The repository root should contain:

```text
ConsentLens/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example
└── consentlens/
    ├── __init__.py
    └── core.py
```

Do not upload `.venv`, Ollama model files, local cache folders or a real `secrets.toml`.

### 3. Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with GitHub and authorize the repository.
3. Select **Create app**.
4. Select the ConsentLens repository, `main` branch and `app.py` as the entrypoint.
5. In **Advanced settings → Secrets**, paste:

```toml
GEMINI_API_KEY = "YOUR_REAL_GEMINI_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

6. Deploy and wait for the build to finish.
7. Open the generated `https://....streamlit.app` URL and test it.

### 4. Test the deployed application

- Use a short public or fictional policy first.
- Run Quick Scan.
- Run AI Quick Analysis.
- Run Full Agentic Analysis.
- Check that original quotations are displayed.
- Ask a follow-up question in Decision Coach.
- Check the Agent activity tab and report downloads.

If Gemini returns HTTP 429, check the API key's project quota and rate limits in Google AI Studio. If the model returns HTTP 403, check API-key validity and Gemini API access.

## Run locally on Windows

Python 3.12 is recommended.

```powershell
Set-Location "F:\Development\Agentic_AI\Agentic-AI-Policy-Advisor"

# Activate your existing environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt

# Run locally using Ollama (if no Gemini key is configured)
python -m streamlit run app.py
```

To use Gemini locally, create `.streamlit\secrets.toml` with:

```toml
GEMINI_API_KEY = "YOUR_REAL_GEMINI_API_KEY"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

The real `secrets.toml` is excluded by `.gitignore`.

To force a provider, set an environment variable in PowerShell:

```powershell
$env:CONSENTLENS_AI_PROVIDER = "gemini"
# or
$env:CONSENTLENS_AI_PROVIDER = "ollama"
```

For local Ollama mode, ensure Ollama is running and `qwen3:0.6b` is installed.

## Architecture

1. Intake and policy classification
2. Policy Reader (Gemini or local Ollama)
3. Evidence-ID and quotation validation
4. Data Practices specialist
5. Third-Party Sharing specialist
6. Rights and Retention specialist
7. Content Licence specialist
8. Privacy Risk Analyst
9. Policy Gap and Ambiguity specialist
10. User Priority Matching
11. Decision Coach

The specialist checks are deterministic Python components that operate on source-linked findings. The workflow is bounded and sequential; it does not launch a separate LLM for every specialist.

## Known limitations

- Some policy websites block automated retrieval or render text with JavaScript.
- Scanned PDFs require OCR; OCR is not included.
- Evidence validation confirms that a quotation exists in the supplied text, not that the AI interpretation is legally correct.
- Absence from the supplied document does not prove a practice is absent from other policies, notices or settings.
- Gemini API quotas, model availability, billing and data handling depend on the Google AI Studio project and current terms. Check those before public use. See [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) and [Gemini API terms](https://ai.google.dev/gemini-api/terms).
- ConsentLens does not accept terms or change user settings on the user's behalf.

## License

Add the license required by your hackathon or project team before public release.
