# 09. Testing & Verification Strategy

This document describes the reproducible test and profiling suite inside `deployment_optimization/` and defines how both baseline (pre-optimization) and post-optimization builds must be verified.

---

## 1. Current Test & Profiling Inventory

### Profiling Scripts (`deployment_optimization/profiling/`)
1. [memory_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/memory_profiler.py): Subprocess-isolated measurement of baseline Python, dashboard imports, live `streamlit run app.py` server startup + 3 WebSocket sessions, individual models, co-resident ONNX + TF, 25 repeated multi-face predictions + 30 `gra_net` calls, preprocessing copies (`200×200`, `1024×768`, `4000×3000`), and synthetic `1280×720` WebRTC frame load.
2. [model_loading_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/model_loading_profiler.py): Subprocess-isolated cold load timing/RAM per model, duplicate session RAM probe, `AppTest` navigation cache-reuse check, and 3-thread concurrent `@st.cache_resource` cold-miss test.
3. [cpu_profiler.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/profiling/cpu_profiler.py): Measures wall latency, CPU time, effective cores, `_YUNET_LOCK` contention, thread count, and peak RSS across `1`, `2`, `3`, and `5` simultaneous users and repeated multi-user runs.

### Automated Tests (`deployment_optimization/tests/`)
1. [test_single_user.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_single_user.py): Scenario 1 (`AppTest` Single Person upload, `AppTest` Group + Emotion upload, direct ONNX + Emotion pipeline).
2. [test_two_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_two_users.py): Scenario 2 (`2` concurrent user threads + real `streamlit run app.py` server with `2` simultaneous WebSocket sessions).
3. [test_three_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_three_users.py): Scenario 3 (`3` concurrent user threads + real `streamlit run app.py` server with `3` simultaneous WebSocket sessions).
4. [test_five_users.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_five_users.py): Scenarios 4 & 5 (`5` concurrent user threads + `3` users × `5` repeated analyses = `15` requests).
5. [test_session_isolation.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_session_isolation.py): `AppTest` `st.session_state` isolation, 5-user concurrent SQLite registration/auth/history scoping, and `LiveInferenceProcessor.latest_instance` audit check.
6. [test_model_loading.py](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/tests/test_model_loading.py): Protected SHA-256 hash verification, `api_engine` `@lru_cache` reuse, concurrent `@st.cache_resource` cold-miss dedup, `AppTest` multi-page rerun stability, and Emotion TTA-5 contract.

---

## 2. How to Run the Suite

```powershell
# 1. Run memory, model-loading, and CPU/concurrency profilers
.\venv\Scripts\python.exe deployment_optimization\profiling\memory_profiler.py
.\venv\Scripts\python.exe deployment_optimization\profiling\model_loading_profiler.py
.\venv\Scripts\python.exe deployment_optimization\profiling\cpu_profiler.py

# 2. Run the new deployment optimization tests
.\venv\Scripts\python.exe -m pytest deployment_optimization\tests -v

# 3. Run the existing repository regression suite (must remain 100% green after any future change)
.\venv\Scripts\python.exe -m pytest tests -v
```

---

## 3. Distinction Between Local Simulation & Actual Deployment Testing

- **What our local suite verifies**:
  - Functional correctness of all inference paths, SHA-256 model integrity, `st.session_state` isolation, SQLite concurrent user scoping, thread-pool latency/memory scaling, and real local `streamlit run` WebSocket session startup/health.
- **What requires post-implementation staging / container testing before claiming production readiness**:
  1. **Memory-capped Docker test** (`docker run --memory=2560m --cpus=1.0` or `--memory=2g --cpus=2.0`) running **2–3 concurrent headless browser uploads** (e.g., Playwright uploading `12 MP` photos with Emotion enabled simultaneously) to validate zero Linux OOM `SIGKILL` (`exit 137`) and `/_stcore/health` 200 OK responsiveness under true cgroup limits.
  2. **Numerical equivalence regression**: Bitwise / `1e-5` tolerance checks against `tests/baseline/{agevision,gra,emotion}.npz` and `tests/test_ml_pipeline.py` after any preprocessing optimization (e.g., crop-first `emotion/preprocessing.py`).
  3. **Live Camera cross-session Playwright test**: Two simultaneous browser contexts where User A streams WebRTC while User B navigates `Home` -> `Analyze` -> `Settings`, confirming User A's stream stays active.
