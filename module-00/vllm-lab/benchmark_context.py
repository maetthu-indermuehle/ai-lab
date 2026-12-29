import json
import statistics
import time
import urllib.request
import uuid

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "qwen3-4b"

SIZES = [128, 512, 1024, 2048, 3500]
RUNS = 3


def benchmark(size):
    prompt = (
        f"Scenario {uuid.uuid4().hex}\n"
        "Consider the following Kubernetes resources:\n"
        + " pod" * size
        + "\nExplain in detail how Kubernetes handles rolling updates."
    )

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": 128,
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
    last = None
    usage = None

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
                if choice.get("delta", {}).get("content"):
                    now = time.perf_counter()

                    if first is None:
                        first = now

                    last = now

            if chunk.get("usage"):
                usage = chunk["usage"]

    end = time.perf_counter()

    if usage is None or first is None or last <= first:
        raise RuntimeError("Incomplete or insufficient response")

    return {
        "input": usage["prompt_tokens"],
        "output": usage["completion_tokens"],
        "ttft": (first - start) * 1000,
        "decode": (
            (usage["completion_tokens"] - 1)
            / (last - first)
        ),
        "latency": end - start,
    }


print(f"Model: {MODEL}")
print(f"Runs per size: {RUNS}")

print(
    f"\n{'Input tokens':>12} "
    f"{'Output tokens':>13} "
    f"{'TTFT (ms)':>12} "
    f"{'Decode tok/s':>14} "
    f"{'Latency (s)':>12}"
)

for size in SIZES:
    benchmark(size)  # Warmup

    results = [benchmark(size) for _ in range(RUNS)]

    def median(key):
        return statistics.median(r[key] for r in results)

    print(
        f"{median('input'):>12.0f} "
        f"{median('output'):>13.0f} "
        f"{median('ttft'):>12.2f} "
        f"{median('decode'):>14.2f} "
        f"{median('latency'):>12.3f}",
        flush=True,
    )