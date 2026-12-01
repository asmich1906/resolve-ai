import pandas as pd
import engine


def test_pii_scrubbing():
    sample = "Mera naam Ramesh Verma hai, phone 9876543210 aur Aadhaar 1234 5678 9012 hai."
    cleaned = engine._scrub_free_text(sample, ["Ramesh Verma"])
    assert "9876543210" not in cleaned
    assert "1234 5678 9012" not in cleaned
    assert "Ramesh Verma" not in cleaned
    assert "[REDACTED]" in cleaned


def test_pipeline_k_anonymity():
    result = engine.run()
    assert "clusters" in result
    assert "briefs" in result
    for cluster in result["clusters"]:
        assert cluster["size"] >= 5  # K-anonymity guardrail check


def test_zombie_reemergence_metric():
    result = engine.run()
    assert 0.0 <= result["zombie_reemergence_pct"] <= 100.0
