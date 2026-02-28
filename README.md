# Multimodal Retrieval Lab

**Production-ready multimodal retrieval system built with OpenCLIP +
Qdrant + FastAPI + Streamlit**

------------------------------------------------------------------------

## Badges

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--B%2F32-orange.svg)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-00BFFF.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

------------------------------------------------------------------------

## Overview

Multimodal Retrieval Lab is a production-like multimodal search system
that supports:

-   🔎 Text → Image retrieval\
-   🖼️ Image → Image similarity search\
-   📊 Full retrieval evaluation (Recall@K, mAP@K, nDCG@K, MRR)\
-   ⚡ Latency profiling (p50 / p95)\
-   🧱 Configurable backbone (OpenCLIP variants)\
-   🐳 Docker-based deployment

Designed for practical ML engineering and portfolio demonstration.

------------------------------------------------------------------------

## Core Architecture

1.  **Embedding Layer**
    -   OpenCLIP (ViT-B/32 default)
    -   FP16 inference
    -   Batched GPU processing
2.  **Vector Database**
    -   Qdrant (cosine similarity)
    -   Payload metadata support
3.  **Retrieval Layer**
    -   Text → Image
    -   Image → Image
    -   Optional hybrid search (dense + metadata)
4.  **Evaluation Harness**
    -   Recall@1/5/10
    -   mAP@10
    -   nDCG@10
    -   MRR@10
    -   Latency metrics
5.  **Serving**
    -   FastAPI backend
    -   Streamlit UI
    -   Docker Compose setup

------------------------------------------------------------------------

## Dataset

### Primary Benchmark

-   Flickr8k (Image--Text Retrieval Benchmark)

### Optional

-   Flickr30k (extended benchmark)
-   Custom image folder (demo mode)

------------------------------------------------------------------------

## 📁 Project Structure

    multimodal-retrieval-lab/
    │
    ├── src/
    │   ├── embeddings/
    │   ├── datasets/
    │   ├── qdrant/
    │   ├── search/
    │   ├── eval/
    │   ├── api/
    │   └── ui/
    │
    ├── configs/
    ├── scripts/
    ├── docker/
    ├── artifacts/
    └── README.md

------------------------------------------------------------------------

## Quick Start

``` bash
# Clone repository
git clone https://github.com/<your-username>/multimodal-retrieval-lab.git
cd multimodal-retrieval-lab

# Install dependencies
pip install -r requirements.txt

# Run indexing
python scripts/index.py

# Run API
python scripts/run_api.py

# Run UI
python scripts/run_ui.py
```

------------------------------------------------------------------------

## Evaluation Metrics

The project includes a full retrieval evaluation pipeline with:

-   Recall@K
-   mAP@K
-   nDCG@K
-   MRR@K
-   Latency benchmarking

Evaluation results are stored in:

    artifacts/eval_results.json

------------------------------------------------------------------------

## Future Extensions

-   Hybrid dense + sparse retrieval
-   Lightweight reranker module
-   Flickr30k benchmark comparison
-   Backbone comparison (ViT-B vs ViT-L)

------------------------------------------------------------------------

## Project Goals

This project demonstrates:

-   Multimodal embeddings
-   Vector search engineering
-   Retrieval evaluation
-   Modular ML architecture
-   Deployable ML systems

------------------------------------------------------------------------

## 📄 License

MIT License

------------------------------------------------------------------------

Built for ML engineering portfolio • 2026
