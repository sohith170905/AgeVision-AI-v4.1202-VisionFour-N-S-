# AgeVision AI — Concurrent User Deployment Optimization Audit

Audit-only workspace created under `deployment_optimization/` (on branch `realworld-upgrade`, with **zero modifications** to existing application code, model weights, registry hashes, schemas, or UI).

## Objective

Investigate why the deployed Streamlit application crashes or becomes unavailable when 2–3 users simultaneously upload images and run AI predictions, profile memory/CPU/model-loading/image-processing/session-isolation behavior, and deliver an actionable, reversible optimization plan before modifying production code.

## Contents

### Audit Reports
- [01_PROJECT_ARCHITECTURE_AUDIT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/01_PROJECT_ARCHITECTURE_AUDIT.md) — End-to-end execution paths across Streamlit (`app.py`), FastAPI (`api/main.py`), `inference/`, `emotion/`, `services/`, and `models/`.
- [02_MEMORY_PROFILING.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/02_MEMORY_PROFILING.md) — Isolated process memory measurements (startup, per-model RAM, TF+ORT co-residency, 12 MP preprocessing spikes, repeated runs, WebRTC stream load).
- [03_MODEL_LOADING_AUDIT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/03_MODEL_LOADING_AUDIT.md) — `@st.cache_resource` vs `@lru_cache` vs uncached emotion API loads, duplicate session risks, `_clean_problem_modules`, and thread pools.
- [04_CONCURRENCY_AUDIT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/04_CONCURRENCY_AUDIT.md) — 1, 2, 3, and 5 simultaneous user benchmarks, CPU utilization, `_YUNET_LOCK` contention, timeout thread abandonment, and `api_engine` native crash.
- [05_IMAGE_PROCESSING_AUDIT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/05_IMAGE_PROCESSING_AUDIT.md) — Image decode, full-res YuNet buffers, per-face full-image RGB->BGR copies, Laplacian `CV_64F`, redundant draws, and `st.session_state` retention.
- [06_SESSION_ISOLATION_AUDIT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/06_SESSION_ISOLATION_AUDIT.md) — `st.session_state` & SQLite user scoping verification plus the confirmed `LiveInferenceProcessor.latest_instance` cross-session termination bug.
- [07_DEPLOYMENT_FAILURE_ANALYSIS.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/07_DEPLOYMENT_FAILURE_ANALYSIS.md) — Root-cause failure synthesis, Streamlit Community Cloud resource constraints, and confirmed vs. potential vs. non-reproduced classification.
- [08_OPTIMIZATION_PROPOSAL.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/08_OPTIMIZATION_PROPOSAL.md) — Prioritized, asset-safe optimizations (P0–P3) with expected gains.
- [09_TESTING_STRATEGY.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/09_TESTING_STRATEGY.md) — Profiler/test execution commands and staging verification requirements.
- [10_FINAL_AUDIT_REPORT.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/10_FINAL_AUDIT_REPORT.md) — Comprehensive executive summary, measurements, root causes, recommendations, risks, and rollback plan.

### Profilers (`profiling/`)
- [memory_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/memory_profiler.py)
- [cpu_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/cpu_profiler.py)
- [model_loading_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/model_loading_profiler.py)

### Concurrent & Isolation Tests (`tests/`)
- [test_single_user.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_single_user.py)
- [test_two_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_two_users.py)
- [test_three_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_three_users.py)
- [test_five_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_five_users.py)
- [test_session_isolation.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_session_isolation.py)
- [test_model_loading.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_model_loading.py)

### Logs (`logs/`)
- [logs/README.md](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/README.md) plus measured `.json` and `.log` outputs.
