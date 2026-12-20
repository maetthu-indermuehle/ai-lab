from pathlib import Path
import re
from huggingface_hub import model_info
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
if __name__ == "__main__":
    path = Path("revision.txt")
    if not path.exists():
        sha = model_info(repo).sha
        if not re.fullmatch("[0-9a-f]{40}", sha or ""):
            raise ValueError("Unexpected model revision")
        with path.open("x") as f:
            print(sha, file=f)
    print(path.read_text().strip())
