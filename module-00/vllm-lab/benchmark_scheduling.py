import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "qwen3-4b"

origin = time.perf_counter()


def generate(name, delay, max_tokens):
    time.sleep(delay)

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Scenario {name}: Explain Kubernetes "
                    "architecture and its components in great detail."
                ),
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    first = None
    tokens = None

    print(
        f"{name}: submitted at {start - origin:.3f}s",
        flush=True,
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            line = line.decode().strip()

            if not line.startswith("data:"):
                continue

            data = line[5:].strip()

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            for choice in chunk.get("choices", []):
                content = choice.get("delta", {}).get("content")

                if content and first is None:
                    first = time.perf_counter()
                    print(
                        f"{name}: first token at "
                        f"{first - origin:.3f}s",
                        flush=True,
                    )

            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]

    end = time.perf_counter()

    if first is None or tokens is None:
        raise RuntimeError(f"{name}: incomplete response")

    print(
        f"{name}: finished at {end - origin:.3f}s "
        f"({tokens} tokens, "
        f"TTFT {(first - start) * 1000:.1f}ms)",
        flush=True,
    )


requests = [
    ("A", 0.0, 512),
    ("B", 0.5, 64),
    ("C", 1.0, 64),
    ("D", 1.5, 64),
]

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [
        executor.submit(generate, *request)
        for request in requests
    ]

    for future in futures:
        future.result()