# 06. Session Isolation & Shared-State Audit

This audit evaluates per-user state isolation across Streamlit `st.session_state`, cached model resources, SQLite persistence, guest mode, and WebRTC Live Camera state.

---

## 1. Confirmed Isolation Guarantees

1. **Streamlit `st.session_state` Isolation (`app.py`, verified in `test_session_isolation.py`)**:
   - Each browser WebSocket connection creates a distinct Streamlit `AppSession` with an independent `session_id` and isolated `st.session_state` dictionary.
   - `AppTest` verification (`test_streamlit_apptest_session_state_is_isolated`) confirmed that `theme_preference`, `navigation_page`, `guest_prediction_history`, `_cached_single_bundle`, and `_cached_group_bundle` do not leak between sessions.
   - Live `streamlit run app.py` WebSocket tests (`2` and `3` clients) verified unique `session_id` assignment (`uuid4`) per client.
2. **Guest Mode Isolation (`app.py:7507-7530, 8070-8101, 8222-8248`)**:
   - Guest history (`guest_prediction_history`, `guest_emotion_history`, capped at `1,000` rows) lives exclusively in `st.session_state` and never writes to `data/app.db`.
3. **Registered User Database Isolation (`app.py:8037-8287`, `services/accounts.py`, `services/legacy_claims.py`)**:
   - All queries on `prediction_history`, `emotion_prediction_history`, `user_consent`, and `user_preferences` filter strictly by `user_id = :user_id` (plus verified `legacy_account_claims` where `claimed_by_user_id = :user_id AND status = 'verified'`).
   - Concurrent 5-user SQLite registration, authentication, and scoped read/write verification (`test_sqlite_concurrent_user_writes_and_scoped_reads`) passed with zero cross-user data leakage.
4. **In-Memory Image Privacy**:
   - Uploaded images and snapshots are decoded from `BytesIO` without writing uploaded image files to disk, and `get_analysis_id()` (`app.py:8026-8034`) stores only per-session random UUIDs rather than raw image hashes in the database.

---

## 2. Confirmed Cross-Session Isolation Bug (Critical for Live Camera)

### `LiveInferenceProcessor.latest_instance` Process-Wide Singleton (`app.py:9025, 9057, 9303, 8467-8491`)
- **Location**:
  - `app.py:9025`: `class LiveInferenceProcessor(VideoProcessorBase): ... latest_instance = None`
  - `app.py:9057, 9303`: `LiveInferenceProcessor.latest_instance = self` (written in `__init__` and on every `recv()` frame!)
  - `app.py:8467-8472`: `_stop_live_webrtc_worker()` executes `LiveInferenceProcessor.stop_latest()`, calling `inst.close()` and clearing `latest_instance = None`.
  - `app.py:8487-8488`: **Top-level script code** executes:
    ```python
    if page != "📷 Live Camera":
        _stop_live_webrtc_worker()
    ```
- **Failure Mechanism Under Multi-User Concurrency**:
  1. User A opens **📷 Live Camera** and starts a live WebRTC stream (`LiveInferenceProcessor.latest_instance` now points to User A's processor).
  2. User B loads the app (`Home`), signs in, or switches from `Analyze` to `Settings` (`page != "📷 Live Camera"`).
  3. User B's Streamlit script execution hits `app.py:8488`, calling `_stop_live_webrtc_worker()` -> `LiveInferenceProcessor.stop_latest()`.
  4. **User B forcibly shuts down User A's `LiveInferenceProcessor`** (`_stop_event.set()`, clears `_snapshot_items`, `last_boxes`, `last_predictions`), terminating User A's live camera inference across session boundaries!
  5. Conversely, if User A and User B both open Live Camera simultaneously, `latest_instance` silently overwrites User A's reference with User B's instance, leaving User A's background threads unmanaged if User A later navigates away (`ctx._get_worker()` fallback only stops `ctx` if `streamlit-webrtc` internal `_get_worker` exists).

---

## 3. Shared Process-Wide Resources & Cross-Session Side Effects

| Resource | Scope | Protected Against Cross-User Data Leak? | Cross-Session Side Effect / Risk |
|---|---|---|---|
| `load_clientscan_model()` (`ORT Session`) | Process-wide (`@st.cache_resource`) | Yes (stateless forward pass) | Concurrent `session.run()` contends on CPU threads (`4` intra-op threads × N users); memory spikes shared by all users |
| `load_group_face_detector()` (`YuNet`) | Process-wide (`@st.cache_resource`) | Yes in `app.py` (via `_YUNET_LOCK`); **NO in `inference/api_engine.py`** | `app.py` serializes detection across all users via `_YUNET_LOCK`; `api_engine.py` crashes with `0xc0000374` |
| `cached_emotion_predictor()` (`EmotionPredictor`) | Process-wide (`@st.cache_resource`) | Yes (`_model_lock` RLock) | All users serialize through `EmotionPredictor._model_lock` |
| `cached_database_engine()` (`SQLAlchemy Engine`) | Process-wide (`@st.cache_resource`) | Yes (`user_id` scoped queries) | Default SQLite `journal_mode=delete` serializes writes across all sessions |
| `_st_script_runner._clean_problem_modules` (`app.py:27-39`) | Process-wide monkeypatch | N/A | Disables Streamlit's per-rerun `keras.backend.clear_session()` for all sessions |
| `st.session_state` (`_cached_single_bundle`, `_cached_group_bundle`, `emotion_*_cache`, `live_snapshot_*`) | Per-session | Yes | Holds decoded full-res `PIL.Image` + `annotated` + `cropped_faces` in RAM for every idle/active session until route change or logout |
| `LiveInferenceProcessor.latest_instance` (`app.py:9025`) | **Process-wide class attribute** | **NO (Cross-Session Interference Bug)** | Any user leaving or not on Live Camera kills another active user's Live Camera processor |
