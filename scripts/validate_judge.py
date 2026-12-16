import os
import json
from pathlib import Path

import requests

MODEL = "openai/gpt-oss-120b"

response = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"
    },
    json={
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Judge responses based on correctness. "
                    "Return only A, B or TIE."
                )
            },
            {
                "role": "user",
                "content": (
                    "Question: What is 2 + 2?\n"
                    "Response A: 4\n"
                    "Response B: 5"
                )
            }
        ],
        "temperature": 0,
        "max_completion_tokens": 1024
    },
    timeout=60
)

response.raise_for_status()
result = response.json()

verdict = (
    result["choices"][0]["message"]["content"] or ""
).strip().upper()

report = {
    "provider": "Groq",
    "requested_model": MODEL,
    "returned_model": result.get("model"),
    "http_status": response.status_code,
    "expected_verdict": "A",
    "actual_verdict": verdict,
    "usage": result.get("usage"),
    "smoke_test": "PASS" if verdict == "A" else "FAIL"
}

path = Path("results/judge_validation.json")
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(report, indent=2) + "\n")

print(json.dumps(report, indent=2))

assert verdict == "A", "Unexpected judge verdict"
