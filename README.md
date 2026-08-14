# 🤖 Androide Neural

**Multimodal humanoid AI interface · real-time interaction · voice · camera · 3D frontend**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Live%20Space-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)
![Python](https://img.shields.io/badge/Python-Backend-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-3D-000000?logo=threedotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Space-2496ED?logo=docker&logoColor=white)

> **Live portfolio version:** [DOM-CREATOR/androide-neural-v4](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)

## Overview

Androide Neural is an experimental humanoid AI interface built around a real-time 3D character and multiple interaction modes. The project explores how conversational AI, speech, camera interaction, multilingual UX and external information sources can be combined into a single human-facing interface.

The project began as an engineering experiment and evolved into a portfolio application focused on **interaction design, orchestration and multimodal user experience**.

## What the project demonstrates

- 3D humanoid interface rendered in the browser.
- Conversational AI orchestration.
- Speech recognition and speech output.
- Camera-based interactive behavior.
- Multilingual interface and translation workflow.
- Web and external-source integration.
- Responsive desktop/mobile interface.
- Backend/API separation from the visual layer.
- Containerized deployment on Hugging Face Spaces.

## Architecture

```text
User
  │
  ├── Text / Voice / Camera
  │
  ▼
Browser UI
Three.js + JavaScript
  │
  ▼
Application API
FastAPI / Python
  │
  ├── Conversational model routing
  ├── External information sources
  ├── Translation / language logic
  └── Runtime state
```

The repository contains the earlier V3 engineering baseline. The **current maintained public demo is V4 on Hugging Face**, linked above. The V3 history is intentionally preserved instead of being deleted so the evolution of the project remains visible.

## Repository structure

```text
.
├── app.py              # application backend
├── static/             # browser UI and 3D frontend
├── requirements.txt    # Python dependencies
├── Dockerfile          # container definition
└── README.md
```

## Engineering focus

### Backend

The backend is built around Python and FastAPI, with asynchronous HTTP operations and routing between application capabilities.

### 3D interface

The visual layer uses browser-side JavaScript and Three.js to render and animate the humanoid interface while keeping AI/service calls separated from rendering logic.

### Interaction

The project combines conventional chat UX with voice and camera-driven interaction. The goal is not only to return model output, but to make the interface itself react to the user.

### Deployment

The application is containerized and deployed as a Hugging Face Docker Space.

## Current development direction

The current V4 expands the original V3 concept with a richer multilingual interface, neural voice options, translation workflow, improved mobile behavior and additional interaction modes.

## Why this repository exists

For a portfolio project, the running demo is only half of the story. This repository preserves the code and architectural evolution behind the interface so reviewers can inspect the engineering decisions rather than seeing only a hosted application.

## Author

**Caio Henrique Vasconcelos**  
GitHub: [@CAIO-DOM-VASCONCELOS](https://github.com/CAIO-DOM-VASCONCELOS)  
Hugging Face: [@DOM-CREATOR](https://huggingface.co/DOM-CREATOR)

---

**Status:** active portfolio project · current public demo: V4