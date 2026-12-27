# TerraVue Architecture Overview

## 1. Mission
TerraVue is an AI-powered territorial analysis assistant designed to:
1. Classify Sentinel-2 / EuroSAT satellite imagery into **10 land-use categories**.
2. Detect and compare land-use changes across **two acquisition dates** (`T1` -> `T2`).
3. Deliver **explainable, uncertainty-aware outputs** (Top-3 predictions, confidence scores, uncertainty flags, and Grad-CAM visual saliency maps).

## 2. Modular Package Design

| Package | Responsibility | Status |
| :--- | :--- | :--- |
| `src/config.py` | Centralized typed configuration loaded from `.env` / environment variables | Implemented |
| `src/logging_config.py` | Console + rotating file logging (`logs/terravue.log`) | Implemented |
| `src/vision/` | EuroSAT dataset interface, `ScratchCNN`, `EuroSATResNet18`, `GradCAM`, Top-3/uncertainty inference, bitemporal comparison, F1 Macro evaluation | Architecture ready |
| `src/nlp/` | Natural-language query parsing and structured explanation synthesis | Placeholder |
| `src/rag/` | Land-use & environmental knowledge retrieval | Placeholder |
| `src/agent/` | Multi-module orchestration & human-in-the-loop escalation | Placeholder |
| `src/geospatial/` | GeoTIFF / CRS ingestion, clipping, and temporal alignment | Placeholder |
| `src/reports/` | Automated explainable report generation | Placeholder |

## 3. Target Hardware Profile
Defaults in `src/config.py` and `.env.example` are tuned for **Windows + NVIDIA GeForce RTX 4060 (8GB VRAM)**:
- Automatic Mixed Precision (`TERRAVUE_USE_AMP=true`)
- Conservative batch size (`TERRAVUE_BATCH_SIZE=32`)
- Explicit Grad-CAM hook cleanup via context manager (`with GradCAM(...) as cam:`) to avoid VRAM retention.
