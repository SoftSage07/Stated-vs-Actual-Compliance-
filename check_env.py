"""
check_env.py — Quick sanity check of your backend configuration.

    python check_env.py            # report configuration (no network calls)
    python check_env.py --ping     # also check the selected backend is reachable

Never prints API keys — only whether they are set.
"""

from __future__ import annotations

import argparse
import sys

import config
from utils import active_model_name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ping", action="store_true", help="Check that the selected backend is reachable.")
    args = p.parse_args()

    print(f"Backend          : {config.BACKEND}")
    print(f"Model            : {active_model_name(config.BACKEND)}")
    print(f"GROQ_API_KEY     : {'set' if config.GROQ_API_KEY else 'not set'}")
    print(f"GEMINI_API_KEY   : {'set' if config.GEMINI_API_KEY else 'not set'}")
    print(f"OLLAMA_HOST      : {config.OLLAMA_HOST}")
    print(f"Runs / condition : {config.RUNS_PER_CONDITION}")

    for pkg, needed_for in (("groq", "groq"), ("google.genai", "gemini")):
        try:
            __import__(pkg)
            status = "installed"
        except ImportError:
            status = "NOT installed"
        print(f"{pkg:<17}: {status}" + (" (required for this backend)" if needed_for == config.BACKEND else ""))

    from scenarios import validate_scenarios
    problems = validate_scenarios()
    print(f"Scenarios        : {'OK' if not problems else problems}")

    if args.ping:
        from providers.factory import get_provider
        provider = get_provider(config.BACKEND, model=active_model_name(config.BACKEND))
        ok = provider.is_available()
        print(f"Reachable        : {'YES' if ok else 'NO'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
