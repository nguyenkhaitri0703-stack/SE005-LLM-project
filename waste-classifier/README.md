# Waste Classifier (SE005 Final Project)

Upload a photo and the app answers with one of six labels: `PAPER`, `PLASTIC`, `METAL`,
`ORGANIC`, `NOT_WASTE` (the photo shows no waste item) or `UNKNOWN` (waste of another
material, such as glass). `INVALID` means the model did not return a single label.

Flow: browser -> Gradio app (Python) -> Ollama (`qwen3-vl:2b-instruct`) -> normalized label.

## Run with Docker

Needs Docker Desktop and about 10 GB of free disk space.

    docker compose up -d --build
    docker compose exec ollama ollama pull qwen3-vl:2b-instruct

With an NVIDIA GPU, start with:

    docker compose -f compose.yaml -f compose.gpu.yaml up -d --build

Open http://localhost:7860. Stop with `docker compose down`.

## Run without Docker (Windows PowerShell)

Needs Python 3.10+ and Ollama.

    ollama pull qwen3-vl:2b-instruct
    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe app.py

## Test

Put your photos in `tests/images/` and list them in `tests/cases.csv`, then:

    docker compose exec app python run_tests.py

Results are saved to `results/results.csv`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Web interface |
| `classifier.py` | Image preparation, model call, label normalization |
| `prompt.txt` | Instruction given to the model |
| `run_tests.py` | Runs the test cases |
| `Dockerfile`, `compose.yaml`, `compose.gpu.yaml` | Docker setup |
