import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from google import genai
from app.core.config import get_settings

s = get_settings()
client = genai.Client(api_key=s.gemini_api_key)

texts = [
    "Hello, how are you?",
    "Namaste, aap kaise ho?",
    "नमस्ते, आप कैसे हैं?",
]

for t in texts:
    r = client.models.count_tokens(model=s.gemini_model, contents=t)
    print(f"{r.total_tokens:>3} tokens | {len(t):>3} chars | {t}")
