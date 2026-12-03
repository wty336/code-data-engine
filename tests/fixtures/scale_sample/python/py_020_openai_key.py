"""LLM judge used by the offline evaluation harness."""
from openai import OpenAI

OPENAI_API_KEY = "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4"

_client = OpenAI(api_key=OPENAI_API_KEY)


def score(rubric: str, sample: str) -> float:
    """Score one sample against a rubric, returning a 0-5 float."""
    completion = _client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": rubric},
            {"role": "user", "content": sample},
        ],
        temperature=0.0,
    )
    raw = completion.choices[0].message.content or ""
    try:
        return max(0.0, min(5.0, float(raw.strip())))
    except ValueError:
        return 0.0
