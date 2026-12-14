# 05. Image Processing & Preprocessing Audit

This audit traces every image transformation, array copy, face detector buffer, and UI rendering allocation across uploaded images, snapshots, and live video frames.

---

## 1. End-to-End Image Copy Inventory (Per Upload / Request)

For a single uploaded photo with $N$ detected faces (`MAX_FACES = 80`) and Emotion enabled, the application executes the following allocations in memory:

| Step | Location | Operation & Buffer Copies | Impact on 12 MP (`4000×3000`, `36 MB` raw RGB) |
|---|---|---|---|
| 1 | Streamlit `st.file_uploader` | Holds raw compressed upload bytes in `UploadedFile` / `MediaFileManager` | Retained across reruns while file stays uploaded |
| 2 | `services/uploads.py:13-29` (`decode_image`) | `BytesIO` -> `Image.open` -> `source.load()` -> `ImageOps.exif_transpose` -> `.convert("RGB")` | Up to `~36 MB` uncompressed `RGB` PIL image (up to `120 MB` at `MAX_IMAGE_PIXELS = 40 MP`) |
| 3 | `app.py:6217-6226` (`detect_group_faces`) | `rgb = np.asarray(image.convert("RGB"))` + `bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)` + **full-res** `detector.setInputSize((w, h))` + `detector.detect(bgr)` | Copies `36 MB` RGB + `36 MB` BGR + **allocates multi-scale OpenCV YuNet DNN feature pyramids at full 4000×3000 resolution!** |
| 4 | `app.py:9563` & `6807-6816` (`predict_clientscan_face`) | `crop_with_padding(..., 0.20)` -> **re-crops** `crop_with_padding(..., 0.10)` -> `np.asarray(convert("RGB"))` -> `Image.fromarray` -> `.resize((224,224), BICUBIC)` -> `float32 / 255` -> `(pixels - mean) / std` -> `.transpose(2,0,1)[None,...]` | Re-crops twice per face; creates `224×224×3` float32 tensors sequentially (`N` times) |
| 5 | **`emotion/preprocessing.py:10-32`** (`preprocess_face`) | **Inside `for face_id, bbox in enumerate(face_boxes)` loop**: `rgb = np.asarray(image.convert("RGB"))` -> **`bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`** -> `crop = bgr[y1:y2, x1:x2]` -> `gray` -> `48×48` | **Severe waste**: Converts the **ENTIRE full-resolution image** to RGB and BGR **once per face** (`N` full-frame `36 MB` copies for $N$ faces, up to `80 × 36 MB = 2.88 GB` churn!) just to slice a face bounding box |
| 6 | `emotion/tta.py:12-39` (`build_input_batch`) | Converts `48×48` grayscale to 5 views (`original`, `flip`, `-4°`, `+4°`, `zoom`) into `(5, 48, 48, 1)` `float32` | Tiny (`46 KB` per face) — negligible compared to Step 5 |
| 7 | `services/quality.py:15-46` (`image_quality`, `face_quality`) | `image_quality`: full-res `RGB` -> `GRAY` -> `cv2.Laplacian(gray, cv2.CV_64F)` (`96 MB` float64 buffer on 12 MP!). `face_quality`: calls `np.asarray(image.convert("RGB"))[y1:y2, x1:x2]` **for every face** | Full-res `CV_64F` Laplacian + `N` full-res `np.asarray(image.convert("RGB"))` conversions (`80 × 36 MB` churn at 80 faces!) |
| 8 | `app.py:9635-9636` | Re-crops all `N` faces (`cropped_faces`), runs `draw_detections(image, ...)` (`image.copy()` full-res RGB), stores `{image, cropped_faces, annotated}` in `st.session_state` | Holds `2×` full-res RGB images + `N` PIL face crops in `st.session_state` |
| 9 | `app.py:9897, 10157` (Single) / `10489, 10523, 10689` (Group) | **On every UI rerun**: re-runs `draw_detections(image, ...)` again, encodes full-res `annotated` to PNG (`io.BytesIO`), passes bytes to `st.download_button`, and in Group encodes every face crop to base64 PNG | Repeated CPU/RAM spike on every checkbox/button/tab rerun |
| 10 | `app.py:11704 & 11727` (Live Camera Snapshot) | Decodes `image_bytes` with `decode_image()`, then calls `analyze_uploaded_image(image_bytes)` which **decodes `image_bytes` a second time**; then `draw_live_camera_detections()` converts to `RGBA` + creates full-res `RGBA` overlay + `Image.alpha_composite().convert("RGB")` | Double image decode + `3×` full-resolution RGBA/RGB buffers (`~4×` pixel bytes) |

---

## 2. Measured Preprocessing Memory & Latency Scaling

From [memory_profile.json](file:///C:/Users/sohit/Downloads/GRA_Net_Complete_Project/GRA_Net_Complete/deployment_optimization/logs/memory_profile.json) (`stage = image_preprocessing_copies`, only YuNet loaded — no ONNX/TF models):

| Input Image | Dimensions | Faces Detected | Decode (ms) | Full-Res YuNet (ms) | `emotion/preprocessing.py` + TTA-5 Prep (10 faces, ms) | Annotated PNG Size (KB) | RSS Before (MB) | RSS After (MB) | Peak RSS (MB) | Tracemalloc Peak (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_face.jpg` | `200×200` | `1` | `0.63` | `7.24` | `1.10` | `58.43` | `51.86` | `58.55` | `100.60` | `0.88` |
| `multi_face.jpg` | `1024×768` | `8` | `3.21` | `43.51` | `31.11` | `168.09` | `58.55` | `101.85` | `116.88` | `15.12` |
| `synthetic_12MP` | `4000×3000` | `80` (cap) | `42.97` | `624.69` | `471.69` | `788.17` | `95.84` | **`758.85`** | **`997.02`** | **`229.03`** |

### Why 12 MP Preprocessing Spiked RSS by +901 MB
1. **Unbounded YuNet Detection Resolution (`app.py:6211-6226`)**:
   - Unlike the legacy Haar detector `detect_faces()` (`app.py:6313`, which caps detection scale at `1600 px` max dimension before scaling coordinates back), `detect_group_faces()` passes the **full native upload resolution** (up to `40_000_000` pixels = `40 MP`) straight into `detector.setInputSize((width, height))`.
   - OpenCV's YuNet DNN allocates intermediate feature maps across multiple strides (`8, 16, 32`) proportional to `width × height`. On a `4000×3000` upload, YuNet alone expanded process RSS by hundreds of MB (`95.84 MB -> 758.85 MB` retained / `997.02 MB` peak). On a `40 MP` image (`MAX_IMAGE_PIXELS`), a single upload can spike > `2 GB` just inside YuNet!
2. **Full-Frame Copies Per Face in `emotion/preprocessing.py` and `services/quality.py`**:
   - `emotion/preprocessing.py:14,27`: Converts the full `PIL.Image` to `RGB` NumPy and `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)` on every single face iteration instead of cropping the bounding box first (`image.crop((x1, y1, x2, y2))`).
   - `services/quality.py:40`: Calls `np.asarray(image.convert("RGB"))[y1:y2, x1:x2]` on the full image inside the per-face loop instead of cropping via `image.crop(...)`.
   - `services/quality.py:24`: Computes `cv2.Laplacian(gray, cv2.CV_64F)` at full resolution (`8 bytes/pixel` float64) instead of downsampled or `CV_32F` / cropped variance.
3. **Redundant Crop & Annotation Passes**:
   - `app.py:9563` crops `padding=0.20` for every face even when `selected_backend == "clientscan"`, where `predict_clientscan_face` (`app.py:6807-6808`) discards that crop and re-crops `source_image` with `padding=0.10`.
   - `app.py:9636` creates `annotated = draw_detections(...)`, then `app.py:9897` and `app.py:10489` call `draw_detections(...)` **again** on every rerun.
   - `app.py:11704` + `11727` decode `image_bytes` twice in Live Camera Snapshot mode.
4. **Live Camera Frame Allocation (`app.py:9312-9355`, `ui/live_camera_ui.py:58-180`)**:
   - Every frame in `LiveInferenceProcessor.recv()` performs: `to_ndarray(rgb24)` -> `rgb.copy()` -> `Image.fromarray` -> `draw_live_camera_detections()` (`convert("RGBA")` + full-frame `RGBA` overlay + `Image.alpha_composite` + `convert("RGB")`) -> `np.asarray` -> `av.VideoFrame.from_ndarray`.
   - On `1280×720`, that creates ~`15–20 MB` of transient image objects per frame (`15–30` times per second).
