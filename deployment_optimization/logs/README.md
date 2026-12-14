# Profiling and Test Logs

This directory stores generated output logs and JSON measurements from the scripts in `deployment_optimization/profiling/` and `deployment_optimization/tests/`.

Generated logs are produced on demand and reflect actual local measurements executed against the repository on the host machine (Windows 11 / Python 3.11.9 venv). They do not represent cloud container telemetry unless explicitly labeled.

Typical generated artifacts:
- `memory_profile.json` / `memory_profile.log` — process Working Set, Private Bytes, Peak Working Set, and `tracemalloc` stats across startup, model loading, inference, repeated predictions, image preprocessing, and WebRTC simulation.
- `model_loading_profile.json` / `model_loading_profile.log` — cold-start latency, RAM delta, cache hit/miss behavior, and concurrent initialization timing.
- `cpu_profile.json` / `cpu_profile.log` — CPU utilization, wall latency, thread counts, and lock contention under 1, 2, 3, and 5 concurrent user workloads.
- `concurrency_tests.json` — aggregated results from `deployment_optimization/tests/`.
