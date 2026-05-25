# check_env.py
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)

key = os.environ.get("GROQ_API_KEY", "")
backend = os.environ.get("LLM_BACKEND", "")

print(f"Backend : {backend}")
print(f"Key found: {'YES' if key else 'NO'}")
print(f"Key starts with: {key[:8]}..." if key else "Key is empty!")
print(f"Key length: {len(key)}")