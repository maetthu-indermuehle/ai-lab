import argparse
import json
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--model", default="qwen3-4b")
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()

CONCURRENCY = [1, 2, 4, 8, 16]
MAX_TOKENS = 256


def generate(request_id, barrier):
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Scenario {request_id}: "
                    "Explain in detail how Kubernetes handles "
                    "rolling updates and application availability."
                ),
            }
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    request = urllib.request.Request(
        f"{args.url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    barrier.wait()
    start = time.perf_counter()
    first_token = None
    output_tokens = None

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

                if content and first_token is None:
                    first_token = time.perf_counter()

            if chunk.get("usage"):
                output_tokens = chunk["usage"]["completion_tokens"]

    end = time.perf_counter()

    if first_token is None or output_tokens is None:
        raise RuntimeError("Incomplete streaming response")

    return {
        "start": start,
        "end": end,
        "ttft": first_token - start,
        "latency": end - start,
        "tokens": output_tokens,
        "tokens_per_second": output_tokens / (end - start),
    }


def benchmark(concurrency, run_id):
    barrier = threading.Barrier(concurrency)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(generate, f"{run_id}-{i}", barrier)
            for i in range(concurrency)
        ]
        results = [future.result() for future in futures]

    elapsed = (
        max(r["end"] for r in results)
        - min(r["start"] for r in results)
    )

    return {
        "throughput": sum(r["tokens"] for r in results) / elapsed,
        "ttft": statistics.median(r["ttft"] for r in results),
        "latency": statistics.median(r["latency"] for r in results),
        "per_user": statistics.median(
            r["tokens_per_second"] for r in results
        ),
    }


print("Server:", args.url)
print("Model:", args.model)
print("Max output tokens:", MAX_TOKENS)
print("Runs per concurrency:", args.runs)

print(
    f"\n{'Users':>5} "
    f"{'Total tok/s':>14} "
    f"{'User tok/s':>12} "
    f"{'TTFT (ms)':>12} "
    f"{'Latency (s)':>12}"
)

for concurrency in CONCURRENCY:
    # Warm up the server at this concurrency
    benchmark(concurrency, f"warmup-{concurrency}")

    runs = [
        benchmark(concurrency, f"{concurrency}-{i}")
        for i in range(args.runs)
    ]

    def median(key):
        return statistics.median(r[key] for r in runs)

    print(
        f"{concurrency:>5} "
        f"{median('throughput'):>14.2f} "
        f"{median('per_user'):>12.2f} "
        f"{median('ttft') * 1000:>12.2f} "
        f"{median('latency'):>12.3f}",
        flush=True,
    )