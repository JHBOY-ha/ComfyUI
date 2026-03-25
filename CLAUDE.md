# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is ComfyUI

ComfyUI is a node-based UI and backend for AI image/video generation (Stable Diffusion, Flux, etc.). It uses a graph execution engine where workflows are DAGs of nodes. The backend is Python with an aiohttp async web server. Version 0.18.1, requires Python 3.10+.

## Common Commands

```bash
# Run the server (default: http://127.0.0.1:8188)
python main.py

# Run all tests
python -m pytest tests-unit tests

# Run only unit tests (no GPU required)
python -m pytest tests-unit

# Run a single test file
python -m pytest tests-unit/comfy_test/test_specific.py

# Skip GPU-intensive tests
python -m pytest -m "not inference"

# Lint
ruff check .
```

## Architecture

### Entry Points and Server
- `main.py` — Application entry point. Parses CLI args, loads extra model paths, inits database, starts server.
- `server.py` — aiohttp web server with WebSocket support for real-time job status updates.
- `comfy/cli_args.py` — All CLI argument definitions (listen address, port, device selection, precision, etc.).

### Node System
Nodes are the fundamental unit. Each node is a Python class with:
- `INPUT_TYPES()` classmethod returning required/optional inputs
- `RETURN_TYPES` tuple
- `FUNCTION` string naming the method to call
- `CATEGORY` string for UI organization

Two APIs for defining nodes:
1. **Legacy**: Inherit from `ComfyNodeABC` (in `comfy.comfy_types`), register in `NODE_CLASS_MAPPINGS` dict. Used in `nodes.py` and `comfy_extras/`.
2. **New (v2)**: Use `comfy_api.latest` with `@ComfyExtension`, `io.NodeInput`, `io.NodeOutput` decorators. Versioned API in `comfy_api/`.

Core nodes live in `nodes.py`. Optional/extra nodes are in `comfy_extras/nodes_*.py`. Custom third-party nodes go in `custom_nodes/`.

### Execution Engine
- `execution.py` — Graph execution: dependency resolution, topological sort, caching.
- `comfy_execution/` — Extended execution logic, job tracking, cache strategies (BasicCache, LRUCache, RAMPressureCache, HierarchicalCache).

### ML Core (`comfy/`)
- `sd.py` — Stable Diffusion model loading and wrapping
- `model_management.py` — GPU/CPU memory management, device selection, model loading/unloading
- `model_patcher.py` — LoRA and model weight patching
- `samplers.py` — Diffusion sampling algorithms
- `controlnet.py` — ControlNet support
- `supported_models.py`, `supported_models_base.py` — Model architecture definitions

### Application Layer (`app/`)
- `app/database/` — SQLAlchemy ORM models (assets, tags, metadata). Migrations via Alembic in `alembic_db/`.
- `app/assets/` — Asset management (upload, download, tagging)
- `app/user_manager.py` — User management
- `app/custom_node_manager.py` — Custom node discovery and loading

### API Server (`api_server/`)
- REST routes and services for queue, history, prompts, assets, models

### Path Management
- `folder_paths.py` — Manages paths for models, outputs, inputs. Model directories: checkpoints, loras, vae, clip, controlnet, etc.
- `extra_model_paths.yaml` — Optional config for alternate model storage locations.

## Testing

- `tests-unit/` — Fast CPU-only unit tests organized by module (e.g., `comfy_test/`, `execution_test/`, `assets_test/`)
- `tests/` — Integration tests, some require GPU. Markers: `inference`, `execution`.
- Test deps: `pip install -r tests-unit/requirements.txt`

## Linting

Ruff is the primary linter. Key enabled rules: `N805`, `S307`, `S102`, `E*`, `T*`, `W*`, `F*`. Line length (E501) is not enforced. See `pyproject.toml` for full config.

## Database Migrations

Uses Alembic. Migration scripts in `alembic_db/versions/`. Config in `alembic.ini`.

## Key Conventions

- Node class methods use `s` as the first parameter name instead of `cls` (legacy pattern, N805 rule is enabled but this is the convention).
- `MAX_RESOLUTION = 16384` is a shared constant in `nodes.py`.
- Tensor format for images: `[B, H, W, C]` (batch, height, width, channels) with float32 values 0-1.
- Models are lazily loaded and managed by `comfy.model_management` which handles VRAM/RAM pressure.
