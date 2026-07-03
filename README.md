# FDD Analyst Companion Script

This repository contains the official inference and report-generation companion script for the **FDD Analyst Gemma 4 (GRPO)** model. It is designed to process financial filings (like SEC 10-K/10-Q PDFs or earnings call transcripts), chunk them into diligence-relevant items, run inference, and generate a structured **Considerations report from a Buy-Side Financial Due Diligence (FDD) perspective**.

---

## Model Access & Download

The model weights are hosted on the Hugging Face Hub:
* **Hugging Face Model Repository:** [apardesi/gemma-4-e4b-it-fdd-analyst-grpo-gguf](https://huggingface.co/apardesi/gemma-4-e4b-it-fdd-analyst-grpo-gguf)
* **Hugging Face Model PyTorch Adapter Repository:** [apardesi/gemma-4-e4b-it-fdd-analyst-grpo](https://huggingface.co/apardesi/gemma-4-e4b-it-fdd-analyst-grpo)

To run the local inference engines, download the following GGUF assets from the repository:
* **Base Model GGUF:** `gemma-4-e4b-it-fdd-analyst-grpo-bf16.gguf` (required for text inference)
* **Vision Projector GGUF:** `gemma-4-e4b-it-fdd-analyst-grpo-bf16-mmproj.gguf` (optional, for multimodal vision support in llama.cpp)

---

## Features

* **Auto-Chunking:** Extracts pages from a PDF and chunks them into semantic, sentence-preserving passages (defaults to ~300 words).
* **diligence Filtering:** Employs a pre-configured keywords filter to discard generic boilerplate sections, TOCs, and signature pages, only sending diligence-relevant items to the model.
* **Three Backends Supported:**
  * **Ollama:** Query a locally served model (using the compiled GGUF file).
  * **llama.cpp (GGUF):** Run GGUF weights natively inside Python with GPU acceleration.
  * **Unsloth:** Run adapters or merged model weights via PyTorch.
* **Automated Report Generation:** Automatically parses taxonomy classifications (`LABELS`) and groups findings into Quality of Earnings (QoE), Net Working Capital (NWC), Indebtedness, and Risk categories.

> [!IMPORTANT]  
> **Recommended Backend for Best Results:** While local GGUF-based runtimes (Ollama, llama.cpp) are convenient, the **Unsloth (PyTorch)** backend is recommended for the most accurate and stable results. Because it loads the model via the native Hugging Face tokenizers, it ensures that the model's specialized SFT/GRPO Chain-of-Thought thinking channel tokens (`<|channel>thought` and `<channel|>`) match the training template 1-to-1. Local GGUF runtimes use custom chat template parsers that can introduce subtle prompt drifts or log-probability variations, leading to slight classification discrepancies.

---

## Installation & Setup

Clone this repository and install the basic requirements:

```bash
git clone https://github.com/apardesi/fdd-analyst-model-companion-script.git
cd fdd-analyst-model-companion-script

# Install base PDF parser requirement
pip install pypdf
```

Choose and install dependencies for your preferred inference backend:

### 1. Ollama Backend (Default)
No extra Python packages are required. You only need Ollama running on your local machine.
1. Download the compiled model (or pull it from the Ollama registry):
   ```bash
   ollama run apardesi/fdd-analyst-gemma4
   ```
2. The script will automatically query `http://localhost:11434` to perform inference.

### 2. llama.cpp Backend (Native GGUF in Python)
Requires `llama-cpp-python`. If you have an NVIDIA GPU, compile it with CUDA acceleration enabled:
```bash
# For CUDA acceleration (Linux):
CUDACXX=/usr/local/cuda/bin/nvcc CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

# For CPU-only (standard):
pip install llama-cpp-python
```

### 3. Unsloth Backend (Standard PyTorch / LoRA)
Requires Unsloth and PyTorch. See [Unsloth Installation Guide](https://github.com/unslothai/unsloth#installation-instructions) for details.

---

## How to Use

Run the script by pointing it to a financial PDF file and selecting your backend:

### Using Ollama (Default)
```bash
python fdd_analyst_companion.py \
    --pdf path/to/target_10k.pdf \
    --backend ollama \
    --ollama-model apardesi/fdd-analyst-gemma4
```

### Using llama.cpp (Direct GGUF)
```bash
python fdd_analyst_companion.py \
    --pdf path/to/target_10k.pdf \
    --backend llamacpp \
    --model-path ./gemma-4-e4b-it-fdd-analyst-grpo-bf16.gguf \
    --clip-path ./gemma-4-e4b-it-fdd-analyst-grpo-bf16-mmproj.gguf
```

### Using Unsloth (Adapter or PyTorch Folder)
```bash
python fdd_analyst_companion.py \
    --pdf path/to/target_10k.pdf \
    --backend unsloth \
    --model-path apardesi/gemma-4-e4b-it-fdd-analyst-grpo
```

---

## Output Files

The companion script outputs two files in your execution directory:

1. **`{pdf_name}_diligence_report.md`**: A clean, readable markdown report. Findings are sorted into diligence buckets (QoE, NWC, etc.), showing the affected statements, target passages, and the model's buy-side deal implications and handling advice.
2. **`{pdf_name}_findings.jsonl`**: A raw JSON Lines file containing the structured outputs for each chunk (including the taxonomy classification lists, reasoning steps, and raw generations) for easy downstream parsing.

---

## Additional Command Options

* `--pages 3-20,25`: Restrict extraction to specific pages (1-based indices).
* `--no-filter`: Turn off the keywords filter and evaluate every page chunk in the PDF.
* `--max-words 200`: Adjust target word length per chunk.
* `--max-items 10`: Cap the maximum number of items to run.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
