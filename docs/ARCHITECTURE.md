# Androide Neural — Architecture

## Goal

Androide Neural explores a humanoid conversational interface where the visual character, speech, camera interaction and model-backed responses behave as one application rather than as disconnected demos.

## High-level architecture

```text
User
  │
  ├── text
  ├── microphone
  └── camera
  │
  ▼
Browser interaction layer
  │
  ├── Three.js humanoid rendering
  ├── animation / visual feedback
  ├── speech recognition
  └── speech output
  │
  ▼
FastAPI application layer
  │
  ├── conversation orchestration
  ├── external HTTP calls
  ├── language / translation logic
  └── runtime state
  │
  ▼
External model / information services
```

## Separation of concerns

### Browser layer

The browser owns the interactive experience:

- 3D rendering;
- character reactions;
- microphone/camera controls;
- responsive layout;
- presentation of model output.

### API layer

FastAPI provides a boundary between the browser and model/information services. This prevents the 3D rendering loop from becoming tightly coupled to network orchestration.

### Network layer

`httpx` is used for asynchronous HTTP operations so external calls do not need to block unrelated application work.

## Deployment model

The repository includes a Dockerfile and is designed for containerized deployment. The maintained public portfolio version is hosted as a Hugging Face Docker Space.

## Versioning strategy

The GitHub repository preserves the V3 engineering baseline. The maintained live demo is V4 on Hugging Face. Preserving the earlier version keeps the evolution of the project inspectable rather than rewriting history.

## Engineering roadmap

The strongest next improvements for the repository are:

1. synchronize the current V4 source into GitHub;
2. split application services out of the main backend module;
3. introduce typed configuration for external services;
4. add unit tests for routing and language logic;
5. add browser interaction tests for critical controls;
6. document runtime fallbacks and external dependencies;
7. add structured logging and latency measurements.

## CI

The repository CI currently checks:

- dependency installation;
- Python syntax compilation;
- application module import.

Future CI should add unit/integration tests as the V4 source is synchronized.
