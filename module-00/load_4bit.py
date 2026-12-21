from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-1B-Instruct",
    max_seq_length=1024, load_in_4bit=True
)
print("Device:", next(model.parameters()).device)
print("4-bit flag:", getattr(model, "is_loaded_in_4bit", "unreported"))
print("Peak PyTorch tensor allocation, GiB:",
      round(torch.cuda.max_memory_allocated() / 2**30, 2))
