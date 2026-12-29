import argparse
import json
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:11434")
parser.add_argument("--model", default="llama3.2:3b")
parser.add_argument("--no-think", action="store_true")
args = parser.parse_args()

payload = {
    "model": args.model,
    "prompt": (
        "Explain how Kubernetes handles rolling updates "
        "and application availability in detail."
    ),
    "stream": True,
    "keep_alive": "5m",
    "options": {
        "temperature": 0,
        "seed": 42,
        "num_ctx": 4096,
        "num_predict": 256,
    },
}
if args.no_think:
    payload["think"] = False
    
request = urllib.request.Request(
    f"{args.url}/api/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)

start = time.perf_counter()
first_token = None
stats = None

with urllib.request.urlopen(request, timeout=300) as response:
    for line in response:
        if not line.strip():
            continue

        chunk = json.loads(line)

        if "error" in chunk:
            raise RuntimeError(chunk["error"])

        if chunk.get("response") and first_token is None:
            first_token = time.perf_counter()

        if chunk.get("done"):
            stats = chunk

end = time.perf_counter()

if stats is None:
    raise RuntimeError("Incomplete Ollama response")


def seconds(key):
    return stats.get(key, 0) / 1e9


print(f"Server:            {args.url}")
print(f"Model:             {args.model}")
print(f"Model load time:   {seconds('load_duration'):.3f} s")
print(f"Prompt tokens:     {stats.get('prompt_eval_count', 0)}")
print(f"Cached tokens:     {stats.get('prompt_eval_cached_count', 'N/A')}")
print(f"Prefill time:      {seconds('prompt_eval_duration'):.3f} s")
print(f"Generated tokens:  {stats.get('eval_count', 0)}")
print(f"Decode time:       {seconds('eval_duration'):.3f} s")

if seconds("eval_duration") > 0:
    speed = stats["eval_count"] / seconds("eval_duration")
    print(f"Decode speed:      {speed:.2f} tokens/s")

if first_token is not None:
    print(f"Time to first token: {first_token - start:.3f} s")

print(f"Total latency:     {end - start:.3f} s")