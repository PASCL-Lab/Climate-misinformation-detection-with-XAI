# Climate Misinformation Detection with XAI

> A domain-aware transformer ensemble for explainable, real-time classification of climate-change misinformation.

## Overview

This repository implements a domain-aware transformer pipeline for classifying climate-change claims as true or false, paired with an explainability layer that attributes the decision to individual input tokens. The system fine-tunes a DistilRoBERTa backbone on a curated, augmented climate corpus (CLIMATE-FEVER, social-media claims, and LLM-generated examples), quantises and exports the model to ONNX for fast CPU inference, and combines it with a Google Gemini 2.5 Pro reference in an ensemble decision. A FastAPI backend serves the model from a Fly.io deployment and a Chrome extension surfaces both popup and side-panel interfaces, including a "select text from page" workflow with word-level attributions. The repository contains the training notebooks, the augmented datasets, ONNX export and quantisation scripts, the production backend, the browser extension, and the accompanying paper.

## Research Context

The methodology is documented in the bundled paper *Domain-Aware Transformer Model for Explainable Climate Misinformation Classification* (`Domain_Aware_Transformer_Model_for_Explainable_Climate_Misinformation_Classification___6_pages.pdf`), which motivates the domain-adapted DistilRoBERTa architecture, the augmentation strategy, and the integrated-gradients explainability layer.

## Features

- Binary classifier (True / False) over short climate-change claims
- Word-level attributions via Transformers Interpret (Integrated Gradients) with dynamic thresholding
- Ensemble decision combining the fine-tuned transformer with Google Gemini 2.5 Pro
- ONNX-quantised inference path for low-latency CPU serving
- FastAPI backend deployable to Fly.io with included `Dockerfile` and `fly.toml`
- Chrome extension with popup analysis, persistent side panel, and on-page text selection

## Architecture

The classifier is a DistilRoBERTa-base transformer fine-tuned with a custom classification head on a balanced, augmented corpus of approximately 4,075 examples (52.7% True / 47.3% False) drawn from CLIMATE-FEVER, social-media platforms, and LLM-generated claims. Conflict resolution and similarity-based deduplication are applied during preprocessing, alongside URL removal, hashtag normalisation, mention removal, whitespace normalisation, case standardisation, and noise reduction. The fine-tuned checkpoint is converted via `onnx_coversion.py` and quantised via `quantization.py` into the artefacts under `onnx_models/final_model_augv2_89/`. At inference time, `main.py` runs the ONNX model under ONNX Runtime, computes integrated-gradient attributions over the original PyTorch checkpoint, and fuses the verdict with a Gemini reasoning trace. Reported performance: accuracy 0.892, macro F1 0.891.

## Tech Stack

- **Modeling:** PyTorch, Hugging Face Transformers, Transformers Interpret, ONNX, ONNX Runtime
- **Backend:** FastAPI, Uvicorn / Gunicorn, Google Generative AI SDK, Groq SDK
- **Frontend:** Chrome Extension (Manifest V3) with popup and side panel
- **Deployment:** Docker, Fly.io (CPU-only PyTorch image)

## Getting Started

### Prerequisites

- Python 3.10
- A Google Gemini API key
- Google Chrome (for the extension)
- Docker (for the containerised deployment path)
- Optional: Fly.io CLI (`flyctl`) for cloud deployment

### Installation

```bash
git clone https://github.com/PASCL-Lab/Climate-misinformation-detection-with-XAI.git
cd Climate-misinformation-detection-with-XAI
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key-here" > .env
```

### Running

#### Inference / API (local)

```bash
uvicorn main:app --host 0.0.0.0 --port 8080
```

#### Inference / API (Docker)

```bash
docker build -t cmi-xai .
docker run --rm -p 8080:8080 --env-file .env cmi-xai
```

#### Deploy to Fly.io

```bash
flyctl auth login
flyctl secrets set GEMINI_API_KEY=your-key-here
flyctl deploy
```

#### Training

Fine-tuning, augmentation, and evaluation experiments live in `Notebooks/`:

```bash
jupyter notebook Notebooks/
# Key notebooks:
#   final_model_augv2.ipynb                       # Final training pipeline
#   roberta_model_augv2.ipynb                     # RoBERTa variant
#   Finetuning_roberta_Final.ipynb                # Baseline fine-tuning
#   Customhead_finetuning_climatebert_only two labels.ipynb
```

ONNX export and quantisation can be re-run with:

```bash
python onnx_coversion.py
python quantization.py
```

#### Browser Extension

1. Start the backend (locally or against the Fly.io URL).
2. Open `chrome://extensions/` in Chrome.
3. Enable **Developer mode** (top-right toggle).
4. Click **Load unpacked** and select the `chrome-extension/` directory.
5. The extension icon exposes both a quick-popup analyzer and a persistent side panel with on-page text selection.

## Project Structure

```
main.py                                  # FastAPI app: ONNX inference + Gemini + IG attributions
huggingface.py                           # HF model utilities
onnx_coversion.py                        # PyTorch -> ONNX export
quantization.py                          # Post-training quantisation
requirements.txt
Dockerfile                               # CPU PyTorch image for Fly.io
fly.toml                                 # Fly.io deployment config
backend/model/final_model_augv2_89/      # Fine-tuned PyTorch checkpoint + tokenizer
onnx_models/final_model_augv2_89/        # Exported / quantised ONNX model
Augemented_data/                         # CLIMATE-FEVER + augmented training CSVs
Notebooks/                               # Fine-tuning, ablation, and evaluation notebooks
chrome-extension/                        # Manifest V3 extension (popup + side panel)
Domain_Aware_Transformer_Model_for_Explainable_Climate_Misinformation_Classification___6_pages.pdf
```

## License

This project is the intellectual property of **PASCL Lab**. All rights reserved.

Unauthorized copying, distribution, modification, or use of this codebase, in whole or in part, is strictly prohibited without prior written permission from PASCL Lab.

(c) 2026 PASCL Lab. All rights reserved.
