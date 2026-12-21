# Build your AI lab | Module 00
Use the companion workbook. Run all commands from this directory. Start on an Apple Silicon Mac with native Terminal, Git and uv.

    uv python install 3.12
    uv sync --locked
    uv run --locked python -m unittest -v
    uv run --locked python check_device.py mps
    uv run --locked python pin.py
    uv run --locked python bench.py mps 1

The first download requires internet access. Copy the same revision.txt and uv.lock to Ubuntu. Keep .venv local. Use cuda in place of mps on the RTX machine. On the Mac start Ollama, run ollama pull llama3.2:1b, then uv run --locked python ask_local.py.

    uv run --locked python bench.py cpu 5 > lab/results/mac-cpu.json
    uv run --locked python bench.py mps 5 > lab/results/mac-mps.json

On Ubuntu run the following and return the JSON to the Mac.

    uv run --locked python bench.py cuda 5 > lab/results/rtx4080.json

On Mac run uv run --locked python summary.py. Check that all three rows exist. Keep 128-token trials outside lab/results. Model weights, Python packages and optional Unsloth are not bundled. Use public inputs only. The four empty folders are for later modules.
