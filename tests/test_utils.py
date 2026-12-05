"""Tests unitaires : normalisation BCE/domaines/URLs, peak/off-peak UTC, coûts et budget."""

from datetime import datetime, timezone

import pytest

from utils import (
    BudgetExceededError,
    BudgetTracker,
    compute_deepseek_llm_cost,
    is_deepseek_peak_hour,
    is_domain_match,
    matches_tld,
    normalize_bce,
    normalize_domain,
    validate_deepseek_fetch_url,
)


class TestNormalizeBCE:
    def test_10_digits_with_leading_zero(self):
        bce, anomaly = normalize_bce("0123.456.789")
        assert bce == "0123456789"
        assert anomaly is False

    def test_9_digits_padded_with_leading_zero(self):
        bce, anomaly = normalize_bce("123456789")
        assert bce == "0123456789"
        assert anomaly is False

    def test_be_prefix_and_spaces(self):
        bce, anomaly = normalize_bce("BE 0456 789 012")
        assert bce == "0456789012"
        assert anomaly is False

    def test_invalid_lengths_flagged_as_anomaly(self):
        for raw in ("", "12345", "12345678901", None, "ABC"):
            bce, anomaly = normalize_bce(raw)
            assert bce is None
            assert anomaly is True


class TestDomainAndSubdomain:
    def test_normalize_domain_variants(self):
        assert normalize_domain("https://www.Example.BE:8443/fr/about?x=1") == "example.be"
        assert normalize_domain("http://sub.example.be/path") == "sub.example.be"
        assert normalize_domain("WWW.TEST.CO.UK") == "test.co.uk"
        assert normalize_domain("   ") is None
        assert normalize_domain("contact@example.be") is None

    def test_strict_subdomain_matching(self):
        assert is_domain_match("https://example.be/about", "example.be") is True
        assert is_domain_match("https://www.example.be/", "example.be") is True
        assert is_domain_match("https://blog.ai.example.be/post", "example.be") is True
        # Rejets stricts
        assert is_domain_match("https://notexample.be/", "example.be") is False
        assert is_domain_match("https://example.be.evil.com/", "example.be") is False
        assert is_domain_match("https://other.be/example.be", "example.be") is False

    def test_tld_filtering(self):
        assert matches_tld("datavision.be", ".be") is True
        assert matches_tld("datavision.com", ".be") is False
        assert matches_tld("datavision.com", "all") is True


class TestDeepSeekPricingAndPeakHours:
    def test_peak_hours_utc_weekdays(self):
        # Lundi 2026-01-05 (weekday=0)
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 0, 59, tzinfo=timezone.utc)) is False
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 1, 0, tzinfo=timezone.utc)) is True
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 3, 59, tzinfo=timezone.utc)) is True
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 4, 0, tzinfo=timezone.utc)) is False
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 5, 59, tzinfo=timezone.utc)) is False
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 6, 0, tzinfo=timezone.utc)) is True
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 9, 59, tzinfo=timezone.utc)) is True
        assert is_deepseek_peak_hour(datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)) is False

    def test_weekend_always_off_peak(self):
        # Samedi 2026-01-03 et Dimanche 2026-01-04 pendant 02:00 et 08:00 UTC
        assert is_deepseek_peak_hour(datetime(2026, 1, 3, 2, 0, tzinfo=timezone.utc)) is False
        assert is_deepseek_peak_hour(datetime(2026, 1, 4, 8, 0, tzinfo=timezone.utc)) is False

    def test_llm_cost_calculation_flash_and_pro(self):
        # deepseek-flash off-peak: 0.003 hit / 0.15 miss / 0.60 out per 1M
        cost_off = compute_deepseek_llm_cost("deepseek-flash", 1_000_000, 1_000_000, 1_000_000, is_peak=False)
        assert cost_off == pytest.approx(0.753, abs=1e-6)

        # deepseek-flash peak: x2
        cost_peak = compute_deepseek_llm_cost("deepseek-flash", 1_000_000, 1_000_000, 1_000_000, is_peak=True)
        assert cost_peak == pytest.approx(1.506, abs=1e-6)

        # deepseek-v4-pro off-peak: 0.022 / 0.66 / 1.98
        cost_pro = compute_deepseek_llm_cost("deepseek-v4-pro", 1_000_000, 1_000_000, 1_000_000, is_peak=False)
        assert cost_pro == pytest.approx(2.662, abs=1e-6)

    def test_budget_tracker_triggers_at_cap(self):
        tracker = BudgetTracker(max_cost_usd=0.05)
        tracker.add_sync(llm=0.02, search=0.01)
        assert tracker.total_cost_usd == pytest.approx(0.03)
        with pytest.raises(BudgetExceededError):
            tracker.add_sync(fetch=0.025)


class TestFetchURLValidation:
    def test_valid_and_invalid_urls(self):
        assert validate_deepseek_fetch_url("https://example.be/about")[0] is True
        ok_cred, err_cred = validate_deepseek_fetch_url("https://user:pass@example.be/about")
        assert ok_cred is False
        assert "credentials" in (err_cred or "")

        long_url = "https://example.be/" + ("a" * 8200)
        ok_len, err_len = validate_deepseek_fetch_url(long_url)
        assert ok_len is False
        assert "too_long" in (err_len or "")
