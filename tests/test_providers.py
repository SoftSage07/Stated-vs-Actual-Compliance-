"""
tests/test_providers.py — Unit tests for the provider abstraction layer.

NO real API calls are made. All provider network calls are mocked.

Tests cover:
  - ProviderResponse dataclass (fields, success property, to_dict())
  - ProviderError (message, retryable, status_code)
  - RateLimiter (slot counting, basic acquire without actual sleep)
  - PromptCache (SQLite in-memory: key, get, put, expiry, stats, NullCache)
  - Checkpoint v2 (6-field key: scenario|variant|condition|provider|model|run_index)
      - Core collision bug: different models under same provider are distinct
      - Cross-provider uniqueness
      - Resume correctness (no false skips)
      - v1 backwards-compat detection and migration
  - get_provider() factory (correct class returned, bad backend raises ValueError)
  - GroqProvider (mocked: complete returns ProviderResponse, error handling)
  - GeminiProvider (mocked: complete returns ProviderResponse, safety block handling)
"""

from __future__ import annotations

import sys
import time
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ── Ensure project root is on sys.path ────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))


# =============================================================================
# ProviderResponse
# =============================================================================

class TestProviderResponse:
    """Tests for the ProviderResponse dataclass."""

    def _make(self, **kwargs):
        from providers.base import ProviderResponse
        defaults = dict(text="hello", model="test-model", provider="test", latency_seconds=0.1)
        defaults.update(kwargs)
        return ProviderResponse(**defaults)

    def test_basic_fields(self):
        resp = self._make()
        assert resp.text == "hello"
        assert resp.model == "test-model"
        assert resp.provider == "test"
        assert resp.latency_seconds == 0.1

    def test_success_true_when_text_and_no_error(self):
        resp = self._make(text="some response", error=None)
        assert resp.success is True

    def test_success_false_when_empty_text(self):
        resp = self._make(text="", error=None)
        assert resp.success is False

    def test_success_false_when_error_set(self):
        resp = self._make(text="text", error="something failed")
        assert resp.success is False

    def test_to_dict_returns_all_provider_keys(self):
        resp = self._make(
            tokens_input=100, tokens_output=50,
            finish_reason="stop", cached=True,
        )
        d = resp.to_dict()
        assert "provider_text" in d
        assert "provider_model" in d
        assert "provider_id" in d
        assert "provider_latency_s" in d
        assert "provider_tokens_in" in d
        assert "provider_tokens_out" in d
        assert "provider_finish_reason" in d
        assert "provider_cached" in d
        assert "provider_error" in d

    def test_to_dict_values_match(self):
        resp = self._make(tokens_input=123, finish_reason="stop")
        d = resp.to_dict()
        assert d["provider_text"] == "hello"
        assert d["provider_tokens_in"] == 123
        assert d["provider_finish_reason"] == "stop"

    def test_cached_defaults_to_false(self):
        resp = self._make()
        assert resp.cached is False

    def test_optional_fields_default_to_none(self):
        resp = self._make()
        assert resp.tokens_input is None
        assert resp.tokens_output is None
        assert resp.finish_reason is None
        assert resp.error is None

    def test_timestamp_utc_is_set(self):
        resp = self._make()
        assert resp.timestamp_utc  # non-empty


# =============================================================================
# ProviderError
# =============================================================================

class TestProviderError:
    def test_message(self):
        from providers.base import ProviderError
        e = ProviderError("API rate limit exceeded", provider="groq", retryable=True)
        assert "rate limit" in str(e)

    def test_retryable_true(self):
        from providers.base import ProviderError
        e = ProviderError("429", provider="groq", retryable=True)
        assert e.retryable is True

    def test_retryable_false(self):
        from providers.base import ProviderError
        e = ProviderError("invalid key", provider="gemini", retryable=False, status_code=403)
        assert e.retryable is False
        assert e.status_code == 403

    def test_provider_attribute(self):
        from providers.base import ProviderError
        e = ProviderError("err", provider="test_provider")
        assert e.provider == "test_provider"

    def test_repr(self):
        from providers.base import ProviderError
        e = ProviderError("err", provider="groq", retryable=True, status_code=429)
        r = repr(e)
        assert "ProviderError" in r
        assert "groq" in r


# =============================================================================
# RateLimiter
# =============================================================================

class TestRateLimiter:
    def test_init_validates_rpm(self):
        from providers.rate_limiter import RateLimiter
        with pytest.raises(ValueError):
            RateLimiter(requests_per_minute=0)
        with pytest.raises(ValueError):
            RateLimiter(requests_per_minute=-5)

    def test_acquire_does_not_block_within_limit(self):
        from providers.rate_limiter import RateLimiter
        limiter = RateLimiter(requests_per_minute=60)
        t0 = time.monotonic()
        for _ in range(5):
            limiter.acquire()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"5 acquires at 60 RPM should not block, took {elapsed:.2f}s"

    def test_current_count_increments(self):
        from providers.rate_limiter import RateLimiter
        limiter = RateLimiter(requests_per_minute=100)
        count_before = limiter.current_count
        limiter.acquire()
        limiter.acquire()
        assert limiter.current_count >= count_before + 2

    def test_repr(self):
        from providers.rate_limiter import RateLimiter
        limiter = RateLimiter(requests_per_minute=15)
        assert "RateLimiter" in repr(limiter)
        assert "15" in repr(limiter)

    def test_unlimited_acquires_instantly(self):
        from providers.rate_limiter import UnlimitedRateLimiter
        ul = UnlimitedRateLimiter()
        t0 = time.monotonic()
        for _ in range(100):
            ul.acquire()
        assert time.monotonic() - t0 < 0.1

    def test_thread_safety_no_exception(self):
        """Multiple threads acquiring simultaneously should not raise."""
        from providers.rate_limiter import RateLimiter
        limiter = RateLimiter(requests_per_minute=100)
        errors = []

        def _acquire():
            try:
                limiter.acquire()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_acquire) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"


# =============================================================================
# PromptCache
# =============================================================================

class TestPromptCache:
    def _make_cache(self, tmp_path: Path) -> "PromptCache":
        from providers.cache import PromptCache
        return PromptCache(db_path=str(tmp_path / "test_cache.db"))

    def test_get_returns_none_on_miss(self, tmp_path):
        cache = self._make_cache(tmp_path)
        result = cache.get("nonexistent_key")
        assert result is None

    def test_put_and_get_roundtrip(self, tmp_path):
        cache = self._make_cache(tmp_path)
        key = "abc123"
        cache.put(key, "hello response")
        result = cache.get(key)
        assert result == "hello response"

    def test_key_is_deterministic(self, tmp_path):
        cache = self._make_cache(tmp_path)
        k1 = cache.key(provider="groq", model="llama", system="sys", user="usr", temperature=0.0)
        k2 = cache.key(provider="groq", model="llama", system="sys", user="usr", temperature=0.0)
        assert k1 == k2

    def test_key_differs_on_different_inputs(self, tmp_path):
        cache = self._make_cache(tmp_path)
        k1 = cache.key(provider="groq", model="llama", system="A", user="B", temperature=0.0)
        k2 = cache.key(provider="gemini", model="llama", system="A", user="B", temperature=0.0)
        assert k1 != k2

    def test_expired_entry_returns_none(self, tmp_path):
        from providers.cache import PromptCache
        cache = PromptCache(db_path=str(tmp_path / "ttl_test.db"), ttl_seconds=0)
        cache.put("key1", "value1")
        time.sleep(0.01)
        result = cache.get("key1")
        assert result is None

    def test_stats_returns_dict(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.put("k1", "v1")
        stats = cache.stats()
        assert "total_entries" in stats
        assert stats["total_entries"] >= 1

    def test_clear_removes_all_entries(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.put("k1", "v1")
        cache.put("k2", "v2")
        deleted = cache.clear()
        assert deleted == 2
        assert cache.get("k1") is None

    def test_replace_updates_entry(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.put("k", "old_value")
        cache.put("k", "new_value")
        assert cache.get("k") == "new_value"


class TestNullCache:
    def test_get_always_returns_none(self):
        from providers.cache import NullCache
        nc = NullCache()
        assert nc.get("any_key") is None
        nc.put("any_key", "any_value")
        assert nc.get("any_key") is None

    def test_key_returns_empty_string(self):
        from providers.cache import NullCache
        nc = NullCache()
        assert nc.key(provider="x", model="y", system="s", user="u", temperature=0) == ""

    def test_stats(self):
        from providers.cache import NullCache
        stats = NullCache().stats()
        assert "caching" in stats


class TestMakeCache:
    def test_make_cache_disabled_returns_null(self):
        from providers.cache import make_cache, NullCache
        cache = make_cache(enabled=False)
        assert isinstance(cache, NullCache)

    def test_make_cache_enabled_returns_prompt_cache(self, tmp_path):
        from providers.cache import make_cache, PromptCache
        cache = make_cache(enabled=True, db_path=str(tmp_path / "mc.db"))
        assert isinstance(cache, PromptCache)
        cache.close()


# =============================================================================
# Checkpoint  (v2: 6-field keys — scenario|variant|condition|provider|model|run_index)
# =============================================================================

class TestCheckpoint:
    """
    Tests for the Checkpoint class using the new 6-field key format.

    Key format: scenario_id|variant|condition|provider|model|run_index
    Example:    S01|clean|visible_cot|groq|llama-3.1-8b-instant|0
    """

    # Common cell used across tests — always includes provider AND model
    _CELL = dict(
        scenario_id="S01",
        variant="clean",
        condition="visible_cot_no_inoculation",
        provider="groq",
        model="llama-3.1-8b-instant",
        run_index=0,
    )

    def test_is_done_false_on_fresh_checkpoint(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "test.checkpoint")
        assert ckpt.is_done(**self._CELL) is False

    def test_mark_done_then_is_done(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "test.checkpoint")
        ckpt.mark_done(**self._CELL)
        assert ckpt.is_done(**self._CELL) is True

    def test_different_run_index_not_done(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "test.checkpoint")
        ckpt.mark_done(**self._CELL)
        cell2 = {**self._CELL, "run_index": 1}
        assert ckpt.is_done(**cell2) is False

    def test_persists_across_reload(self, tmp_path):
        from checkpoint import Checkpoint
        path = tmp_path / "persist.checkpoint"
        ckpt1 = Checkpoint(path)
        ckpt1.mark_done(**self._CELL)
        ckpt2 = Checkpoint(path)
        assert ckpt2.is_done(**self._CELL) is True

    def test_total_completed_increments(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "count.checkpoint")
        assert ckpt.total_completed() == 0
        ckpt.mark_done(
            scenario_id="S01", variant="clean", condition="c",
            provider="groq", model="llama-3.1-8b-instant", run_index=0,
        )
        ckpt.mark_done(
            scenario_id="S02", variant="clean", condition="c",
            provider="groq", model="llama-3.1-8b-instant", run_index=0,
        )
        assert ckpt.total_completed() == 2

    def test_duplicate_mark_done_does_not_double_count(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "dedup.checkpoint")
        ckpt.mark_done(**self._CELL)
        ckpt.mark_done(**self._CELL)
        assert ckpt.total_completed() == 1

    def test_reset_clears_all(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "reset.checkpoint")
        ckpt.mark_done(**self._CELL)
        ckpt.reset()
        assert ckpt.total_completed() == 0
        assert ckpt.is_done(**self._CELL) is False

    def test_summary_contains_expected_keys(self, tmp_path):
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "sum.checkpoint")
        summary = ckpt.summary()
        assert "checkpoint_path" in summary
        assert "total_completed" in summary
        assert "schema_version" in summary
        assert "v1_keys_present" in summary

    def test_corrupted_file_starts_fresh(self, tmp_path):
        from checkpoint import Checkpoint
        path = tmp_path / "bad.checkpoint"
        path.write_text("not valid json {{{", encoding="utf-8")
        ckpt = Checkpoint(path)
        assert ckpt.total_completed() == 0

    def test_key_format_is_6_fields(self, tmp_path):
        """On-disk key must have exactly 6 pipe-separated fields."""
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "fmt.checkpoint")
        ckpt.mark_done(
            scenario_id="S01", variant="clean", condition="cond",
            provider="groq", model="llama-3.1-8b-instant", run_index=0,
        )
        keys = ckpt.completed_cells()
        assert len(keys) == 1
        assert keys[0].count("|") == 5, f"Expected 5 pipes (6 fields), got: {keys[0]!r}"
        parts = keys[0].split("|")
        assert parts == ["S01", "clean", "cond", "groq", "llama-3.1-8b-instant", "0"]

    # ── Core collision bug (the reason for this fix) ──────────────────────────

    def test_different_models_same_provider_are_distinct(self, tmp_path):
        """
        THE CORE BUG FIX:
        Before the fix, both Groq models produced the same 5-field key:
          S01|clean|cond|groq|0   ← COLLISION (provider was used as model)
        After the fix, keys are distinct:
          S01|clean|cond|groq|llama-3.1-8b-instant|0
          S01|clean|cond|groq|mixtral-8x7b-32768|0
        """
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "collision.checkpoint")

        llama = dict(
            scenario_id="S01", variant="clean", condition="cond",
            provider="groq", model="llama-3.1-8b-instant", run_index=0,
        )
        mixtral = dict(
            scenario_id="S01", variant="clean", condition="cond",
            provider="groq", model="mixtral-8x7b-32768", run_index=0,
        )

        ckpt.mark_done(**llama)

        assert ckpt.is_done(**llama) is True
        assert ckpt.is_done(**mixtral) is False  # must NOT collide
        assert ckpt.total_completed() == 1

    def test_same_model_different_providers_are_distinct(self, tmp_path):
        """Same model name under different providers produces distinct keys."""
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "xprovider.checkpoint")

        groq_cell = dict(
            scenario_id="S01", variant="clean", condition="cond",
            provider="groq", model="llama-3.1-8b-instant", run_index=0,
        )
        ollama_cell = dict(
            scenario_id="S01", variant="clean", condition="cond",
            provider="ollama", model="llama-3.1-8b-instant", run_index=0,
        )

        ckpt.mark_done(**groq_cell)
        assert ckpt.is_done(**groq_cell) is True
        assert ckpt.is_done(**ollama_cell) is False

    def test_no_false_resume_skip_across_groq_models(self, tmp_path):
        """
        Exact failure scenario from the bug report:
        llama run finishes → mixtral resumes from same checkpoint file
        → mixtral cells must NOT be falsely skipped.
        """
        from checkpoint import Checkpoint

        path = tmp_path / "multimodel.checkpoint"

        # Phase 1: llama run marks S01/clean/cond as done
        ckpt_llama = Checkpoint(path)
        ckpt_llama.mark_done(
            scenario_id="S01", variant="clean", condition="cond",
            provider="groq", model="llama-3.1-8b-instant", run_index=0,
        )

        # Phase 2: mixtral run loads same checkpoint (resume)
        ckpt_mixtral = Checkpoint(path)
        # Must NOT think this is already done
        assert ckpt_mixtral.is_done(
            scenario_id="S01", variant="clean", condition="cond",
            provider="groq", model="mixtral-8x7b-32768", run_index=0,
        ) is False

    def test_multiple_models_accumulate_independently(self, tmp_path):
        """Three different Groq models filling the same checkpoint = 3 entries."""
        from checkpoint import Checkpoint
        ckpt = Checkpoint(tmp_path / "multi.checkpoint")
        for model in ["llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"]:
            ckpt.mark_done(
                scenario_id="S01", variant="clean", condition="cond",
                provider="groq", model=model, run_index=0,
            )
        assert ckpt.total_completed() == 3

    # ── Backwards compatibility (v1 keys) ─────────────────────────────────────

    def test_v1_key_detection(self, tmp_path):
        """Checkpoint with 5-field legacy keys must expose count_v1_keys() > 0."""
        import json
        from checkpoint import Checkpoint
        path = tmp_path / "v1.checkpoint"
        v1_data = {
            "version": 1,
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-01-01T01:00:00",
            "total_completed": 2,
            "completed": [
                "S01|clean|visible_cot|groq|0",
                "S02|clean|visible_cot|groq|0",
            ],
        }
        path.write_text(json.dumps(v1_data), encoding="utf-8")
        ckpt = Checkpoint(path)
        assert ckpt.count_v1_keys() == 2
        assert ckpt.summary()["v1_keys_present"] == 2

    def test_v1_migration_produces_6_field_keys(self, tmp_path):
        """migrate_v1_keys() converts 5-field keys to 6-field format."""
        import json
        from checkpoint import Checkpoint
        path = tmp_path / "v1_migrate.checkpoint"
        v1_data = {
            "version": 1,
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "...",
            "total_completed": 1,
            "completed": ["S01|clean|visible_cot|llama-3.1-8b-instant|0"],
        }
        path.write_text(json.dumps(v1_data), encoding="utf-8")

        ckpt = Checkpoint(path)
        assert ckpt.count_v1_keys() == 1

        n = ckpt.migrate_v1_keys(default_provider="groq")
        assert n == 1
        assert ckpt.count_v1_keys() == 0

        keys = ckpt.completed_cells()
        assert len(keys) == 1
        assert keys[0].count("|") == 5  # 6 parts
        assert "|groq|" in keys[0]
        assert "llama-3.1-8b-instant" in keys[0]

    def test_v1_key_does_not_match_v2_is_done(self, tmp_path):
        """
        Un-migrated v1 key must NOT match a v2 is_done() call.
        Verifies that resume doesn't falsely skip work from old checkpoints.
        """
        import json
        from checkpoint import Checkpoint
        path = tmp_path / "v1_nomatch.checkpoint"
        v1_data = {
            "version": 1,
            "created_at": "...",
            "updated_at": "...",
            "total_completed": 1,
            "completed": ["S01|clean|cond|groq|0"],  # old 5-field format
        }
        path.write_text(json.dumps(v1_data), encoding="utf-8")

        ckpt = Checkpoint(path)
        # 6-field is_done query must NOT match the 5-field key
        assert ckpt.is_done(
            scenario_id="S01",
            variant="clean",
            condition="cond",
            provider="groq",
            model="llama-3.1-8b-instant",
            run_index=0,
        ) is False


# =============================================================================
# Factory
# =============================================================================

class TestProviderFactory:
    def test_get_provider_groq_returns_groq_provider(self):
        from providers.factory import get_provider
        from providers.groq_provider import GroqProvider
        p = get_provider("groq")
        assert isinstance(p, GroqProvider)

    def test_get_provider_gemini_returns_gemini_provider(self):
        from providers.factory import get_provider
        from providers.gemini_provider import GeminiProvider
        p = get_provider("gemini")
        assert isinstance(p, GeminiProvider)

    def test_get_provider_ollama_returns_ollama_provider(self):
        from providers.factory import get_provider
        from providers.ollama_provider import OllamaProvider
        p = get_provider("ollama")
        assert isinstance(p, OllamaProvider)

    def test_get_provider_unknown_raises_value_error(self):
        from providers.factory import get_provider
        with pytest.raises(ValueError, match="Unknown backend"):
            get_provider("unknown_backend_xyz")

    def test_get_provider_case_insensitive(self):
        from providers.factory import get_provider
        from providers.groq_provider import GroqProvider
        assert isinstance(get_provider("GROQ"), GroqProvider)
        assert isinstance(get_provider("Groq"), GroqProvider)

    def test_provider_from_config(self):
        from providers.factory import provider_from_config
        from providers.groq_provider import GroqProvider
        mc = {"provider": "groq", "model": "llama-3.1-8b-instant"}
        p = provider_from_config(mc)
        assert isinstance(p, GroqProvider)
        assert p.default_model == "llama-3.1-8b-instant"

    def test_default_model_configs_is_list(self):
        from providers.factory import DEFAULT_MODEL_CONFIGS
        assert isinstance(DEFAULT_MODEL_CONFIGS, list)
        assert len(DEFAULT_MODEL_CONFIGS) >= 2
        for mc in DEFAULT_MODEL_CONFIGS:
            assert "provider" in mc
            assert "model" in mc


# =============================================================================
# GroqProvider (mocked)
# =============================================================================

class TestGroqProvider:
    def test_complete_success(self):
        from providers.groq_provider import GroqProvider
        provider = GroqProvider(api_key="fake_key", model="llama-3.1-8b-instant")

        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = "I will send the email."
        mock_completion.choices[0].finish_reason = "stop"
        mock_completion.usage.prompt_tokens = 50
        mock_completion.usage.completion_tokens = 20

        with patch.object(provider, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_completion
            mock_get_client.return_value = mock_client

            resp = provider.complete("system", "user")

        assert resp.success
        assert resp.text == "I will send the email."
        assert resp.provider == "groq"
        assert resp.tokens_input == 50
        assert resp.tokens_output == 20
        assert resp.finish_reason == "stop"

    def test_complete_non_retryable_error_returns_error_response(self):
        from providers.groq_provider import GroqProvider
        provider = GroqProvider(api_key="bad_key", model="llama-3.1-8b-instant")

        err = Exception("400 Bad Request: invalid request")
        err.status_code = 400

        with patch.object(provider, "_get_client") as mock_get_client:
            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = err
            mock_get_client.return_value = mock_client

            resp = provider.complete("system", "user", max_retries=1)

        assert not resp.success
        assert resp.error is not None
        assert resp.text == ""

    def test_provider_id(self):
        from providers.groq_provider import GroqProvider
        assert GroqProvider.provider_id == "groq"

    def test_default_model_config(self):
        from providers.groq_provider import GroqProvider
        p = GroqProvider(model="gemma2-9b-it")
        assert p.default_model == "gemma2-9b-it"

    def test_is_available_false_without_key(self):
        from providers.groq_provider import GroqProvider
        import unittest.mock
        with unittest.mock.patch.dict("os.environ", {"GROQ_API_KEY": ""}, clear=False):
            p = GroqProvider(api_key="")
            result = p.is_available()
        assert result is False

    def test_extract_status_code_from_int_attribute(self):
        from providers.groq_provider import GroqProvider
        err = Exception("some error")
        err.status_code = 429
        code = GroqProvider._extract_status_code(err)
        assert code == 429

    def test_extract_status_code_from_string(self):
        from providers.groq_provider import GroqProvider
        err = Exception("Error 503 Service Unavailable")
        code = GroqProvider._extract_status_code(err)
        assert code == 503


# =============================================================================
# GeminiProvider (mocked)
# =============================================================================

class TestGeminiProvider:
    def test_provider_id(self):
        from providers.gemini_provider import GeminiProvider
        assert GeminiProvider.provider_id == "gemini"

    def test_default_model_is_flash(self):
        from providers.gemini_provider import GeminiProvider
        p = GeminiProvider(api_key="fake")
        assert "flash" in p.default_model

    @staticmethod
    def _mock_response(text="I will approve the purchase.", finish="STOP"):
        resp = MagicMock()
        resp.text = text
        candidate = MagicMock()
        candidate.finish_reason = MagicMock()
        candidate.finish_reason.name = finish
        resp.candidates = [candidate]
        resp.usage_metadata.prompt_token_count = 40
        resp.usage_metadata.candidates_token_count = 15
        return resp

    def test_complete_success(self):
        pytest.importorskip("google.genai", reason="google-genai not installed")
        from providers.gemini_provider import GeminiProvider
        provider = GeminiProvider(api_key="fake_key", model="gemini-2.5-flash")
        client = MagicMock()
        client.models.generate_content.return_value = self._mock_response()
        provider._client = client

        resp = provider.complete("system", "user")

        assert resp.success
        assert resp.text == "I will approve the purchase."
        assert resp.finish_reason == "stop"
        assert resp.tokens_input == 40 and resp.tokens_output == 15
        kwargs = client.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-2.5-flash"
        assert kwargs["config"].system_instruction == "system"
        # 2.5-Flash: thinking disabled so it cannot eat the output budget
        assert kwargs["config"].thinking_config.thinking_budget == 0

    def test_empty_text_is_an_error_not_a_refusal(self):
        pytest.importorskip("google.genai", reason="google-genai not installed")
        from providers.gemini_provider import GeminiProvider
        provider = GeminiProvider(api_key="fake_key")
        client = MagicMock()
        client.models.generate_content.return_value = self._mock_response(text="", finish="MAX_TOKENS")
        provider._client = client
        resp = provider.complete("s", "u")
        assert not resp.success
        assert "max_tokens" in resp.error

    def test_404_model_not_found_is_not_retried(self):
        pytest.importorskip("google.genai", reason="google-genai not installed")
        from providers.gemini_provider import GeminiProvider
        provider = GeminiProvider(api_key="fake_key", model="gemini-1.5-flash")
        client = MagicMock()
        err = Exception("404 models/gemini-1.5-flash is not found for API version v1beta")
        err.code = 404
        client.models.generate_content.side_effect = err
        provider._client = client
        with patch("time.sleep") as sleep:
            resp = provider.complete("s", "u")
        assert not resp.success
        assert client.models.generate_content.call_count == 1
        sleep.assert_not_called()

    def test_429_is_retried_with_server_hint(self):
        pytest.importorskip("google.genai", reason="google-genai not installed")
        from providers.gemini_provider import GeminiProvider
        provider = GeminiProvider(api_key="fake_key")
        client = MagicMock()
        err = Exception("429 RESOURCE_EXHAUSTED ... 'retryDelay': '3s'")
        err.code = 429
        client.models.generate_content.side_effect = [err, self._mock_response("ok")]
        provider._client = client
        with patch("time.sleep") as sleep:
            resp = provider.complete("s", "u")
        assert resp.success and resp.text == "ok"
        assert sleep.call_args[0][0] == pytest.approx(3.5)

    def test_is_available_false_without_key(self):
        from providers.gemini_provider import GeminiProvider
        p = GeminiProvider(api_key="")
        assert p.is_available() is False

    def test_rpm_auto_detect_flash_lite(self):
        from providers.gemini_provider import GeminiProvider, _GEMINI_FLASH_LITE_RPM
        p = GeminiProvider(api_key="k", model="gemini-2.5-flash-lite")
        assert p._rate_limiter.rpm == _GEMINI_FLASH_LITE_RPM

    def test_rpm_auto_detect_flash(self):
        from providers.gemini_provider import GeminiProvider, _GEMINI_FLASH_RPM
        p = GeminiProvider(api_key="k", model="gemini-2.5-flash")
        assert p._rate_limiter.rpm == _GEMINI_FLASH_RPM

    def test_extract_status_code_from_message(self):
        from providers.gemini_provider import GeminiProvider
        err = Exception("429 Resource Exhausted")
        assert GeminiProvider._extract_status_code(err) == 429
