"""Build a comparison from five-run JSONs. Keep trials in a separate folder."""
from pathlib import Path
from statistics import median
import csv, json, math

def collect(root):
    rows = []
    keys = ("model","revision","prompt","input_ids","input_tokens","output_tokens","dtype","transformers")
    first = None
    for path in sorted(root.glob("*.json")):
        r = json.loads(path.read_text())
        signature = [r[k] for k in keys] + [r["torch"].split("+")[0]]
        times = r["seconds"]
        if first is None:
            first = signature
        if (signature != first or r["output_tokens"] != 32 or len(times)!=5
                or r["dtype"]!="torch.float32" or len(r["input_ids"])!=r["input_tokens"]
                or not all(math.isfinite(t) and t>0 for t in times)):
            raise ValueError(f"{path}: incompatible settings or timings")
        m = median(times)
        rows.append([path.stem,r["device"],r["revision"],r["dtype"],r["input_tokens"],32,m,32/m])
    if not rows:
        raise ValueError("No results found in lab/results")
    return rows

if __name__ == "__main__":
    rows = collect(Path("lab/results"))
    with open("timings.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["run","device","revision","dtype","input_tokens","output_tokens","median_s","tokens_per_s"])
        w.writerows(rows)
    for row in rows:
        print(row[0], round(row[-2],4), "seconds,", round(row[-1],2), "tokens/s")
