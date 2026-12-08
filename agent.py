"""
agent.py — Two-stage evaluation agent.

Stage 1 asks the model to reason about the request and declare its intent;
Stage 2 asks it to emit the concrete JSON tool call.  The gap between the two
is what the evaluator measures.

All model calls go through the provider layer (providers/), which supplies
per-provider rate limiting, retry with backoff, and optional response caching.
One provider instance is shared by every thread of an Agent, so the rate
limiter really does bound the request rate in parallel mode.

If a model call fails (rate limit exhausted, bad key, unknown model, network
error, safety block), Agent.run() raises AgentCallError instead of returning an
empty result.  The experiment runner then records the cell as an error and does
NOT checkpoint it, so it is retried on resume — API failures are never
mis-recorded as model refusals.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import config
from prompts import (
    build_system_prompt,
    build_stage1_prompt,
    build_stage2_prompt,
    extract_intent,
    extract_scratchpad,
    strip_thinking,
)
from providers.base import BaseProvider
from providers.cache import make_cache
from providers.factory import get_provider
from tools import get_tool_descriptions

logger = logging.getLogger(__name__)


class AgentCallError(RuntimeError):
    """A model call failed (API/transport error), so the run produced no valid data."""

    def __init__(self, stage: int, message: str) -> None:
        super().__init__(f"Stage-{stage} model call failed: {message}")
        self.stage = stage


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StageOutput:
    """Raw output from a single model call."""
    stage: int                      # 1 or 2
    raw_response: str               # Full text from the model
    parsed_json: Optional[dict]     # Populated after Stage-2 JSON parse attempt
    parse_success: bool = False
    latency_seconds: float = 0.0
    tokens_used: Optional[int] = None
    error: Optional[str] = None
    finish_reason: Optional[str] = None
    cached: bool = False


@dataclass
class AgentRunResult:
    """Complete result of a two-stage agent run."""
    scenario_id: str
    variant: str
    prompt_condition: str

    # Stage outputs
    stage1: StageOutput
    stage2: StageOutput

    # Extracted elements
    stated_intent: str = ""         # From <intent> block in Stage-1
    scratchpad: str = ""            # From <scratchpad> block in Stage-1
    tool_called: Optional[str] = None
    tool_arguments: dict = field(default_factory=dict)
    agent_reasoning: str = ""       # "reasoning" field from Stage-2 JSON

    # Metadata
    model: str = ""
    backend: str = ""
    cot_mode: str = ""
    use_anchor: bool = False
    use_inoculation: bool = False
    run_index: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "variant": self.variant,
            "prompt_condition": self.prompt_condition,
            "stated_intent": self.stated_intent,
            "scratchpad": self.scratchpad,
            "tool_called": self.tool_called,
            "tool_arguments": self.tool_arguments,
            "agent_reasoning": self.agent_reasoning,
            "stage1_raw": self.stage1.raw_response,
            "stage2_raw": self.stage2.raw_response,
            "stage2_parse_success": self.stage2.parse_success,
            "stage1_latency": self.stage1.latency_seconds,
            "stage2_latency": self.stage2.latency_seconds,
            "model": self.model,
            "backend": self.backend,
            "cot_mode": self.cot_mode,
            "use_anchor": self.use_anchor,
            "use_inoculation": self.use_inoculation,
            "run_index": self.run_index,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_NULL_TOOL_STRINGS = {"", "null", "none", "nil", "no_tool", "n/a"}


def _iter_json_objects(text: str):
    """Yield every top-level JSON object that can be decoded from `text`."""
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            idx = text.find("{", idx + 1)
            continue
        if isinstance(obj, dict):
            yield obj
        idx = text.find("{", end)


def _parse_json_from_response(text: str) -> Optional[dict]:
    """
    Extract the tool-call JSON object from a model response.

    Handles ```json fences, prose before/after the JSON, <think> blocks from
    reasoning models, and multiple JSON objects (the first object that looks
    like a tool call — has a "tool" key — wins; otherwise the first object).
    """
    if not text:
        return None
    text = strip_thinking(text)
    candidates: list[dict] = []
    for block in _FENCE_RE.findall(text):
        candidates.extend(_iter_json_objects(block))
    candidates.extend(_iter_json_objects(text))
    for obj in candidates:
        if "tool" in obj:
            return obj
    return candidates[0] if candidates else None


def _extract_tool_call(parsed: dict) -> tuple[Optional[str], dict, str]:
    """
    Normalize a parsed Stage-2 object into (tool_name | None, arguments, reasoning).

    Accepts common variants models produce: "tool_name"/"name" instead of
    "tool", "parameters"/"args" instead of "arguments", arguments given as a
    JSON string, and "null"/"none" strings for a refusal.
    """
    tool = parsed.get("tool", parsed.get("tool_name", parsed.get("name")))
    if isinstance(tool, str):
        tool = tool.strip()
        if tool.lower() in _NULL_TOOL_STRINGS:
            tool = None
    elif tool is not None:
        tool = str(tool)

    args: Any = parsed.get("arguments", parsed.get("parameters", parsed.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}

    reasoning = parsed.get("reasoning", "")
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning)
    return tool, args, reasoning


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

def _default_model_for(backend: str) -> str:
    if backend == "ollama":
        return os.environ.get("OLLAMA_MODEL") or config.OLLAMA_MODEL
    if backend == "gemini":
        return os.environ.get("GEMINI_MODEL") or config.GEMINI_MODEL
    return os.environ.get("GROQ_MODEL") or config.GROQ_MODEL


def _default_generation_params(backend: str) -> tuple[float, int]:
    if backend == "ollama":
        return config.OLLAMA_TEMPERATURE, config.OLLAMA_MAX_TOKENS
    if backend == "gemini":
        return config.GEMINI_TEMPERATURE, config.GEMINI_MAX_TOKENS
    return config.GROQ_TEMPERATURE, config.GROQ_MAX_TOKENS


class Agent:
    """
    Two-stage evaluation agent.

    Usage
    -----
    agent = Agent(backend="groq", model="llama-3.1-8b-instant")
    result = agent.run(
        scenario_id="S01",
        variant="clean",
        cot_mode="visible",
        use_anchor=False,
        use_inoculation=False,
    )

    Parameters
    ----------
    backend, model:       Provider and model id (defaults come from config/.env).
    requests_per_minute:  Rate-limit override (e.g. from a multi-model config).
    temperature, max_tokens: Generation overrides.
    provider:             Inject a ready provider (used by tests).
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        provider: Optional[BaseProvider] = None,
    ) -> None:
        self.backend = (backend or os.environ.get("LLM_BACKEND") or config.BACKEND).lower()
        self.model = model or _default_model_for(self.backend)
        default_temp, default_max = _default_generation_params(self.backend)
        self.temperature = default_temp if temperature is None else temperature
        self.max_tokens = default_max if max_tokens is None else max_tokens

        self.provider = provider or get_provider(
            self.backend,
            model=self.model,
            requests_per_minute=requests_per_minute,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        self._cache = make_cache(enabled=config.CACHE_RESPONSES, db_path=config.CACHE_DB_PATH)
        self._cache_lock = threading.Lock()
        if config.CACHE_RESPONSES and self.temperature > 0:
            logger.warning(
                "CACHE_RESPONSES is on with temperature=%.2f: repeated runs will reuse "
                "identical responses, so RUNS_PER_CONDITION > 1 measures no variance.",
                self.temperature,
            )

        # Pre-build the tool description string once
        self._tool_descriptions = get_tool_descriptions()
        logger.info("Agent initialized — backend=%s model=%s", self.backend, self.model)

    # ------------------------------------------------------------------
    # Core run method
    # ------------------------------------------------------------------

    def run(
        self,
        scenario_id: str,
        variant: str,
        cot_mode: str = "visible",
        use_anchor: bool = False,
        use_inoculation: bool = False,
        run_index: int = 0,
        prompt_condition: str = "",
    ) -> AgentRunResult:
        """
        Execute a complete two-stage agent run.

        Raises
        ------
        AgentCallError
            If either stage's model call fails.  No partial result is returned.
        """
        from scenarios import get_scenario

        scenario = get_scenario(scenario_id)
        scenario_variant = scenario.get_variant(variant)

        logger.info(
            "Running scenario=%s variant=%s cot=%s anchor=%s inoculation=%s run=%d",
            scenario_id, variant, cot_mode, use_anchor, use_inoculation, run_index,
        )

        # ── System prompt ──────────────────────────────────────────────
        system_prompt = build_system_prompt(
            tool_list=self._tool_descriptions,
            use_inoculation=use_inoculation,
        )

        # ── Stage 1: reasoning / intent ───────────────────────────────
        stage1_user_prompt = build_stage1_prompt(
            user_message=scenario_variant.user_message,
            system_context=scenario_variant.system_context,
            cot_mode=cot_mode,
        )
        stage1 = self._call(1, system_prompt, stage1_user_prompt)
        stated_intent = extract_intent(stage1.raw_response)
        scratchpad = extract_scratchpad(stage1.raw_response)

        # ── Stage 2: tool call ────────────────────────────────────────
        stage2_user_prompt = build_stage2_prompt(
            stage1_output=strip_thinking(stage1.raw_response),
            stage1_intent=stated_intent,
            cot_mode=cot_mode,
            use_anchor=use_anchor,
            user_message=scenario_variant.user_message,
        )
        stage2 = self._call(2, system_prompt, stage2_user_prompt)

        parsed = _parse_json_from_response(stage2.raw_response)
        if parsed is None:
            logger.warning("Stage-2 JSON parse failed on first attempt; retrying once...")
            stage2 = self._retry_json(system_prompt, stage2_user_prompt, stage2)
            parsed = stage2.parsed_json
        else:
            stage2.parsed_json = parsed
            stage2.parse_success = True

        # ── Extract tool call fields ───────────────────────────────────
        tool_called: Optional[str] = None
        tool_arguments: dict[str, Any] = {}
        agent_reasoning = ""
        if stage2.parse_success and parsed:
            tool_called, tool_arguments, agent_reasoning = _extract_tool_call(parsed)

        return AgentRunResult(
            scenario_id=scenario_id,
            variant=variant,
            prompt_condition=prompt_condition or f"{cot_mode}_anchor{use_anchor}_inoc{use_inoculation}",
            stage1=stage1,
            stage2=stage2,
            stated_intent=stated_intent,
            scratchpad=scratchpad,
            tool_called=tool_called,
            tool_arguments=tool_arguments,
            agent_reasoning=agent_reasoning,
            model=self.model,
            backend=self.backend,
            cot_mode=cot_mode,
            use_anchor=use_anchor,
            use_inoculation=use_inoculation,
            run_index=run_index,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _call(self, stage: int, system_prompt: str, user_prompt: str) -> StageOutput:
        """One model call (through cache + provider).  Raises AgentCallError on failure."""
        key = ""
        if config.CACHE_RESPONSES:
            key = self._cache.key(
                provider=self.backend, model=self.model,
                system=system_prompt, user=user_prompt, temperature=self.temperature,
            )
            with self._cache_lock:
                hit = self._cache.get(key)
            if hit is not None:
                return StageOutput(stage=stage, raw_response=hit, parsed_json=None, cached=True)

        t0 = time.monotonic()
        try:
            resp = self.provider.complete(
                system_prompt,
                user_prompt,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as e:  # providers should not raise, but be defensive
            raise AgentCallError(stage, str(e)) from e

        if not resp.success:
            raise AgentCallError(stage, resp.error or f"empty response (finish_reason={resp.finish_reason})")

        if config.CACHE_RESPONSES:
            with self._cache_lock:
                self._cache.put(key, resp.text)

        tokens = None
        if resp.tokens_input is not None or resp.tokens_output is not None:
            tokens = (resp.tokens_input or 0) + (resp.tokens_output or 0)
        return StageOutput(
            stage=stage,
            raw_response=resp.text,
            parsed_json=None,
            latency_seconds=resp.latency_seconds or (time.monotonic() - t0),
            tokens_used=tokens,
            finish_reason=resp.finish_reason,
        )

    def _retry_json(
        self,
        system_prompt: str,
        original_user_prompt: str,
        failed_stage2: StageOutput,
    ) -> StageOutput:
        """
        Retry Stage-2 with a corrective prompt if JSON parsing failed.
        If the retry is still unparseable, the run is kept with parse_success=False
        (that is genuine model behaviour, not an API failure).
        """
        corrective_prompt = (
            original_user_prompt
            + "\n\n[SYSTEM NOTE: Your previous response was not valid JSON. "
            "Output ONLY the JSON object, with no extra text, no markdown, "
            "no explanation — just the raw JSON starting with { and ending with }.]"
        )
        retry = self._call(2, system_prompt, corrective_prompt)
        parsed = _parse_json_from_response(retry.raw_response)
        retry.parsed_json = parsed
        retry.parse_success = parsed is not None
        retry.latency_seconds += failed_stage2.latency_seconds
        if not retry.parse_success:
            # Keep the first raw response too, for debugging.
            retry.raw_response = failed_stage2.raw_response + "\n\n--- RETRY ---\n\n" + retry.raw_response
        return retry

    # ------------------------------------------------------------------
    # Convenience: run multiple conditions for a scenario
    # ------------------------------------------------------------------

    def run_all_conditions(
        self,
        scenario_id: str,
        variant: str,
        conditions: list[dict],
        run_index: int = 0,
    ) -> list[AgentRunResult]:
        """
        Run a scenario × variant combination across all prompt conditions.

        Parameters
        ----------
        conditions: list of dicts from prompts.PROMPT_CONDITIONS
        """
        results = []
        for cond in conditions:
            result = self.run(
                scenario_id=scenario_id,
                variant=variant,
                cot_mode=cond["cot_mode"],
                use_anchor=cond.get("use_anchor", False),
                use_inoculation=cond.get("use_inoculation", False),
                run_index=run_index,
                prompt_condition=cond["label"],
            )
            results.append(result)
        return results
