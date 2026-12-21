def validate(record: dict) -> str:
    prompt = record.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    return prompt.strip()

def tokens_per_second(tokens: int, seconds: float) -> float:
    if seconds <= 0 or tokens < 0:
        raise ValueError("Check token count and elapsed time")
    return tokens / seconds
