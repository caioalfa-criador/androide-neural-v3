# 🤖 Androide Neural

**Multimodal humanoid AI interface · real-time interaction · voice · camera · 3D frontend**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Live%20Space-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)
![Python](https://img.shields.io/badge/Python-Backend-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-3D-000000?logo=threedotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Space-2496ED?logo=docker&logoColor=white)

> **Live portfolio version:** [DOM-CREATOR/androide-neural-v4](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)
>
> **Current V4 source mirror:** [`live-v4/`](./live-v4/)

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
- Automated GitHub ↔ Hugging Face source synchronization.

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

## Repository layout

```text
.
├── live-v4/            # automatically synchronized current Hugging Face V4 source
├── app.py              # preserved V3 backend baseline
├── static/             # preserved V3 browser UI
├── docs/               # architecture documentation
├── .github/workflows/  # CI + Hugging Face synchronization
├── requirements.txt
├── Dockerfile
└── README.md
```

The repository deliberately keeps both generations:

- **root V3 source** preserves the earlier engineering baseline and history;
- **`live-v4/`** mirrors the maintained Hugging Face Space automatically.

That makes the evolution inspectable without rewriting history.

## Engineering focus

### Backend

The backend is built around Python and FastAPI, with asynchronous HTTP operations and routing between application capabilities.

### 3D interface

The visual layer uses browser-side JavaScript and Three.js to render and animate the humanoid interface while keeping AI/service calls separated from rendering logic.

### Interaction

The project combines conventional chat UX with voice and camera-driven interaction. The goal is not only to return model output, but to make the interface itself react to the user.

### Deployment

The application is containerized and deployed as a Hugging Face Docker Space.

### Repository automation

A GitHub Actions workflow mirrors the maintained Hugging Face V4 source into `live-v4/`. It commits only when the deployed source actually changes, so reviewers can inspect the current code directly from GitHub.

## Documentation

- [Architecture notes](./docs/ARCHITECTURE.md)
- [Current V4 source](./live-v4/)

## Author

**Caio Henrique Vasconcelos**  
GitHub: [@CAIO-DOM-VASCONCELOS](https://github.com/CAIO-DOM-VASCONCELOS)  
Hugging Face: [@DOM-CREATOR](https://huggingface.co/DOM-CREATOR)

---

**Status:** active portfolio project · current public demo: V4