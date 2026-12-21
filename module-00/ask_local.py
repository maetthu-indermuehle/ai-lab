import json
from urllib.request import Request, urlopen

payload = {
    "model": "llama3.2:1b",
    "prompt": "Explain a Kubernetes pod in two sentences.",
    "stream": False,
    "options": {"temperature": 0, "num_predict": 64}
}
request = Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"}
)
with urlopen(request, timeout=120) as response:
    result = json.load(response)
print(result["response"])
print("Generated tokens:", result["eval_count"])
print("Total seconds:", result["total_duration"] / 1e9)
print("Load seconds:", result["load_duration"] / 1e9)

from metrics import tokens_per_second
print("Decode tokens/s:", tokens_per_second(result["eval_count"], result["eval_duration"]/1e9))
