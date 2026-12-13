"""Offline checks for ConsentLens 2.2. Does not contact Ollama."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from consentlens import core  # noqa: E402


def main() -> int:
    policy_path = ROOT / "sample_demosocial_policy.txt"
    policy = policy_path.read_text(encoding="utf-8")

    candidates, total = core._candidate_passages(policy, max_chars=8200, max_passages=12)
    categories = {item["primary_category"] for item in candidates}
    required = {
        "Data collection",
        "Data use and purposes",
        "Third-party sharing",
        "Retention and deletion",
        "User rights and controls",
        "Uploaded content and licences",
        "Security practices",
    }
    missing = required - categories
    assert not missing, f"Missing expected categories: {sorted(missing)}"

    # A statement saying AI training is not specified must not be treated as
    # proof that AI training occurs.
    assert "AI training and automated processing" not in categories
    gaps = {item["topic"] for item in core._v22_policy_gaps(policy)}
    assert "AI training" in gaps
    assert "Information remaining after account deletion" in gaps

    evidence_map = {item["passage_id"]: item for item in candidates}
    raw = [{"evidence_id": item["passage_id"], "ai_interpretation": ""} for item in candidates]
    resolved, rejected = core._resolve_evidence_ids(raw, evidence_map)
    assert rejected == 0
    assert len(resolved) == len(candidates)
    assert all(item["quote"] in policy for item in resolved)
    assert len({item["evidence_id"] for item in resolved}) == len(resolved)

    # Invalid and duplicate evidence IDs must be rejected.
    bad_raw = [
        {"evidence_id": "E9999", "ai_interpretation": "Unsupported"},
        {"evidence_id": candidates[0]["passage_id"], "ai_interpretation": "First"},
        {"evidence_id": candidates[0]["passage_id"], "ai_interpretation": "Duplicate"},
    ]
    good, bad_count = core._resolve_evidence_ids(bad_raw, evidence_map)
    assert len(good) == 1 and bad_count == 2

    # Quick Scan is deterministic and does not call Ollama.
    scan = core.run_quick_scan("DemoSocial", policy)
    assert scan["analysis_mode"] == "Quick Scan"
    assert scan["policy_characters_processed"] == len(policy)

    print("ConsentLens 2.2 offline verification: PASSED")
    print(f"Candidate passages: {total}; selected: {len(candidates)}")
    print(f"Rule-supported source passages: {len(resolved)}")
    print(f"Potential gap checks: {len(gaps)}")
    print("No Ollama request was made by this verification script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
