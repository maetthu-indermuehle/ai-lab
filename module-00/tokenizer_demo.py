from transformers import AutoTokenizer
from pathlib import Path

tok = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    revision=Path("revision.txt").read_text().strip()
)

for text in ["Kubernetes", "Hello world", "Hello Earth", "Hallo Welt", "Hyvää huomenta"]:
    ids = tok.encode(text, add_special_tokens=False)

    print("Text:", text)
    print("Token IDs:", ids)
    print("Tokens:", tok.convert_ids_to_tokens(ids))
    print("Token count:", len(ids))
    print("Decoded:", tok.decode(ids))
    print()

    
    messages = [
    {"role": "system", "content": "You are a Kubernetes expert."},
    {"role": "user", "content": "Explain what a pod is."}
]

formatted = tok.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print(formatted)


print("User prompt tokens:", len(tok.encode(
    messages[1]["content"], add_special_tokens=False
)))

print("Full conversation tokens:", len(tok.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True
)))