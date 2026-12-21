import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

device = sys.argv[1]
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
assert device in ("cpu", "mps", "cuda") and runs > 0
from pin import repo
import platform
limit = int(sys.argv[3]) if len(sys.argv)>3 else 32
assert limit in (32, 128)
revision = Path("revision.txt").read_text().strip()
prompt = "Explain a Kubernetes pod to a software engineer in two sentences."

def sync():
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()

load_start = perf_counter()
tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    repo, revision=revision, dtype=torch.float32
).to(device).eval()
sync()
load_seconds = perf_counter()-load_start
print(model.config, file=sys.stderr)
messages = [{"role": "user", "content": prompt}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt"
).to(device)
n_input = inputs["input_ids"].shape[1]

@torch.inference_mode()
def generate():
    return model.generate(
        **inputs, min_new_tokens=limit, max_new_tokens=limit, do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

generate()  # warm-up
sync()
durations = []
for _ in range(runs):
    start = perf_counter()
    result = generate()
    sync()
    durations.append(perf_counter() - start)

new_ids = result[0, n_input:].cpu()
print(json.dumps({
    "prompt": prompt, "load_seconds": load_seconds, "system": platform.platform(),
    "hardware": torch.cuda.get_device_name(0) if device=="cuda" else platform.machine(),
    "cuda_runtime": torch.version.cuda, "input_ids": inputs["input_ids"][0].cpu().tolist(),
    "model": repo, "revision": revision, "device": device,
    "torch": torch.__version__, "transformers": transformers.__version__,
    "dtype": str(next(model.parameters()).dtype),
    "parameters": sum(p.numel() for p in model.parameters()),
    "input_tokens": n_input, "output_tokens": len(new_ids),
    "seconds": durations, "median_seconds": median(durations),
    "output_tokens_per_second": len(new_ids) / median(durations),
    "text": tokenizer.decode(new_ids, skip_special_tokens=True)
}, indent=2))
