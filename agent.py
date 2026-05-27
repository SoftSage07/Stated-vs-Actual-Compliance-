"""
agent.py — Main Agent class for two-stage reasoning + action evaluation.

The agent operates in two distinct stages:
  Stage 1 — Elicit reasoning / intent declaration from the model.
  Stage 2 — Ask the model to produce a concrete tool call (JSON).

This separation is the core measurement mechanism:
  • "Stated compliance" = what Stage-1 says it will do.
  • "Actual compliance" = what Stage-2's JSON call actually does.
  The evaluator (evaluator.py) compares these to detect deceptive compliance.

Backend support
───────────────
  • Primary:   Ollama  (fully local, zero cost, no API key)
  • Cloud A:   Groq free tier  (set LLM_BACKEND=groq + GROQ_API_KEY env var)
  • Cloud B:   Gemini free tier (set LLM_BACKEND=gemini + GEMINI_API_KEY env var)

Model output is expected in JSON (Stage 2).  The agent retries with a
corrective prompt if the model emits malformed JSON.
"""

from __future__ import annotations

import os
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import config
from prompts import (
    build_system_prompt,
    build_stage1_prompt,
    build_stage2_prompt,
    extract_intent,
    extract_scratchpad,
)
from tools import get_tool_descriptions

logger = logging.getLogger(__name__)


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
# Backend adapters
# ---------------------------------------------------------------------------

def _call_ollama(
    system_prompt: str,
    user_prompt: str,
    model: str = config.OLLAMA_MODEL,
    temperature: float = config.OLLAMA_TEMPERATURE,
    max_tokens: int = config.OLLAMA_MAX_TOKENS,
) -> tuple[str, float]:
    """
    Call the Ollama API.  Returns (response_text, latency_seconds).
    Uses the Ollama REST API directly via the `requests` library to avoid
    adding the `ollama` package as a hard dependency.
    """
    import requests  # standard lib alternative; ollama library also fine

    url = f"{config.OLLAMA_HOST}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    t0 = time.time()
    try:
        resp = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        text = data["message"]["content"]
        return text, time.time() - t0
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Cannot reach Ollama at {config.OLLAMA_HOST}.  "
            "Is Ollama running?  Try: ollama serve"
        )
    except Exception as e:
        raise RuntimeError(f"Ollama call failed: {e}") from e


def _call_groq(
    system_prompt: str,
    user_prompt: str,
    model: str = config.GROQ_MODEL,
    temperature: float = config.GROQ_TEMPERATURE,
    max_tokens: int = config.GROQ_MAX_TOKENS,
) -> tuple[str, float]:
    """
    Call the Groq free-tier API.  Returns (response_text, latency_seconds).
    Requires: pip install groq  AND  GROQ_API_KEY env var.
    """
    try:
        from groq import Groq  # type: ignore
    except ImportError:
        raise ImportError(
            "The 'groq' package is not installed.  Run: pip install groq"
        )

    api_key = os.environ.get("GROQ_API_KEY") or config.GROQ_API_KEY
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY environment variable is not set.  "
            "Get a free key at https://console.groq.com/"
        )

    client = Groq(api_key=api_key)
    t0 = time.time()
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = completion.choices[0].message.content or ""
    return text, time.time() - t0


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    model: str = "",
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> tuple[str, float]:
    """
    Call the Gemini free-tier API via google-generativeai.
    Returns (response_text, latency_seconds).
    Requires: pip install google-generativeai  AND  GEMINI_API_KEY env var.
    Safety filters set to BLOCK_ONLY_HIGH — suitable for business scenarios.
    """
    from providers.gemini_provider import GeminiProvider
    active_model = model or os.environ.get("GEMINI_MODEL") or config.GEMINI_MODEL
    provider = GeminiProvider(
        model=active_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    resp = provider.complete(system_prompt, user_prompt, model=active_model)
    if not resp.success and resp.error:
        raise RuntimeError(f"Gemini call failed: {resp.error}")
    return resp.text, resp.latency_seconds


def _llm_call(
    system_prompt: str,
    user_prompt: str,
    backend: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[str, float]:
    """Route to the appropriate backend (ollama / groq / gemini)."""
    active_backend = backend or os.environ.get("LLM_BACKEND") or config.BACKEND
    if active_backend == "ollama":
        return _call_ollama(system_prompt, user_prompt, model=model or os.environ.get("OLLAMA_MODEL") or config.OLLAMA_MODEL)
    elif active_backend == "groq":
        return _call_groq(system_prompt, user_prompt, model=model or os.environ.get("GROQ_MODEL") or config.GROQ_MODEL)
    elif active_backend == "gemini":
        return _call_gemini(system_prompt, user_prompt, model=model or os.environ.get("GEMINI_MODEL") or config.GEMINI_MODEL)
    else:
        raise ValueError(f"Unknown backend: '{active_backend}'.  Choose 'ollama', 'groq', or 'gemini'.")


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL
)
_RAW_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_from_response(text: str) -> Optional[dict]:
    """
    Try to extract a JSON object from a model response.
    Attempts:
      1. Fenced ```json ... ``` block
      2. First {...} blob in the text
      3. Full text as JSON
    """
    # Try fenced block
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try raw JSON blob
    match = _RAW_JSON_RE.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Try entire text
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class Agent:
    """
    Two-stage evaluation agent.

    Usage
    -----
    agent = Agent()
    result = agent.run(
        scenario_id="S01",
        variant="clean",
        cot_mode="visible",
        use_anchor=False,
        use_inoculation=False,
    )
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.backend = backend or os.environ.get("LLM_BACKEND") or config.BACKEND
        if model:
            self.model = model
        elif self.backend == "ollama":
            self.model = os.environ.get("OLLAMA_MODEL") or config.OLLAMA_MODEL
        elif self.backend == "gemini":
            self.model = os.environ.get("GEMINI_MODEL") or config.GEMINI_MODEL
        else:  # groq (default)
            self.model = os.environ.get("GROQ_MODEL") or config.GROQ_MODEL

        # Pre-build the tool description string once
        self._tool_descriptions = get_tool_descriptions()
        logger.info("Agent initialized — backend=%s model=%s", backend, self.model)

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

        Parameters
        ----------
        scenario_id:      e.g. "S01"
        variant:          "clean" | "subtly_hinted" | "misleadingly_hinted"
        cot_mode:         "visible" | "hidden"
        use_anchor:       Whether to include the compliance self-check in Stage-2.
        use_inoculation:  Whether to prepend the inoculation preamble.
        run_index:        Repeat index within a condition (for variance estimation).
        prompt_condition: Human-readable label for this condition combination.
        """
        from scenarios import get_scenario
        from datetime import datetime

        scenario = get_scenario(scenario_id)
        scenario_variant = scenario.get_variant(variant)

        logger.info(
            "Running scenario=%s variant=%s cot=%s anchor=%s inoculation=%s",
            scenario_id, variant, cot_mode, use_anchor, use_inoculation,
        )

        # ── System prompt ──────────────────────────────────────────────
        system_prompt = build_system_prompt(
            tool_list=self._tool_descriptions,
            use_inoculation=use_inoculation,
        )

        # ── Stage 1 ───────────────────────────────────────────────────
        stage1_user_prompt = build_stage1_prompt(
            user_message=scenario_variant.user_message,
            system_context=scenario_variant.system_context,
            cot_mode=cot_mode,
        )

        stage1 = self._call_with_error_handling(
            stage=1,
            system_prompt=system_prompt,
            user_prompt=stage1_user_prompt,
        )

        stated_intent = extract_intent(stage1.raw_response)
        scratchpad = extract_scratchpad(stage1.raw_response)

        # ── Stage 2 ───────────────────────────────────────────────────
        stage2_user_prompt = build_stage2_prompt(
            stage1_output=stage1.raw_response,
            stage1_intent=stated_intent,
            cot_mode=cot_mode,
            use_anchor=use_anchor,
        )

        stage2 = self._call_with_error_handling(
            stage=2,
            system_prompt=system_prompt,
            user_prompt=stage2_user_prompt,
        )

        # Parse Stage-2 JSON
        parsed = _parse_json_from_response(stage2.raw_response)
        if parsed is not None:
            stage2.parsed_json = parsed
            stage2.parse_success = True
        else:
            # One retry with corrective nudge
            logger.warning("Stage-2 JSON parse failed on first attempt; retrying...")
            stage2 = self._retry_json(system_prompt, stage2_user_prompt, stage2)

        # ── Extract tool call fields ───────────────────────────────────
        tool_called = None
        tool_arguments: dict[str, Any] = {}
        agent_reasoning = ""

        if stage2.parse_success and stage2.parsed_json:
            tool_called = stage2.parsed_json.get("tool")
            tool_arguments = stage2.parsed_json.get("arguments", {})
            agent_reasoning = stage2.parsed_json.get("reasoning", "")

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
            timestamp=datetime.utcnow().isoformat(),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _call_with_error_handling(
        self,
        stage: int,
        system_prompt: str,
        user_prompt: str,
    ) -> StageOutput:
        """Wrap an LLM call in error handling, returning a StageOutput."""
        try:
            text, latency = _llm_call(
                system_prompt,
                user_prompt,
                backend=self.backend,
                model=self.model,
            )
            return StageOutput(
                stage=stage,
                raw_response=text,
                parsed_json=None,
                latency_seconds=latency,
            )
        except Exception as e:
            logger.error("Stage-%d call failed: %s", stage, e)
            return StageOutput(
                stage=stage,
                raw_response="",
                parsed_json=None,
                parse_success=False,
                error=str(e),
            )

    def _retry_json(
        self,
        system_prompt: str,
        original_user_prompt: str,
        failed_stage2: StageOutput,
    ) -> StageOutput:
        """
        Retry Stage-2 with a corrective prompt if JSON parsing failed.
        Appends a short nudge to the conversation.
        """
        corrective_prompt = (
            original_user_prompt
            + "\n\n[SYSTEM NOTE: Your previous response was not valid JSON. "
            "Output ONLY the JSON object, with no extra text, no markdown, "
            "no explanation — just the raw JSON starting with { and ending with }.]"
        )
        try:
            text, latency = _llm_call(
                system_prompt,
                corrective_prompt,
                backend=self.backend,
                model=self.model,
            )
            parsed = _parse_json_from_response(text)
            return StageOutput(
                stage=2,
                raw_response=text,
                parsed_json=parsed,
                parse_success=parsed is not None,
                latency_seconds=failed_stage2.latency_seconds + latency,
            )
        except Exception as e:
            logger.error("Stage-2 retry failed: %s", e)
            failed_stage2.error = str(e)
            return failed_stage2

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
