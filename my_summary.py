"""Build a comparison from five-run JSONs. Keep trials in a separate folder."""
from pathlib import Path

import json

def collect(root):
    paths = root.glob("*.json")
    revision = None
    for path in sorted(paths):
        r = json.loads(path.read_text())
        if revision is None:
            revision = r["revision"]
        elif revision != r["revision"]:
            raise ValueError(f"{path}: revision {r['revision']} does not match {revision}")    
        print("Device:", r["device"], "Median Seconds:" , round(r["median_seconds"], 4), "Tokens/s:", round(r["output_tokens_per_second"], 2))
    

if __name__ == "__main__":
    rows = collect(Path("lab/results"))
"""     with open("timings.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["run","device","revision","dtype","input_tokens","output_tokens","median_s","tokens_per_s"])
        w.writerows(rows)
    for row in rows:
        print(row[0], round(row[-2],4), "seconds,", round(row[-1],2), "tokens/s") """
