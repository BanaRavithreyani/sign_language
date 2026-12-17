from __future__ import annotations

import base64
import html
import os
import time
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT_DIR / "images"
DEFAULT_BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")

FALLBACK_GESTURES = [
    "Hello",
    "OK",
    "Home",
    "I Love You",
    "Thank You",
    "Sorry",
    "Accident",
    "Danger",
    "Call",
    "Fire",
    "Pain",
    "Help",
    "No",
    "Yes",
    "Police",
    "Request",
    "Tension",
    "Thief",
    "Sad",
    "Anger",
]

st.set_page_config(page_title="Sign Language Detection System", layout="wide")

st.markdown(
    """
    <style>
      .title-box {
        background: #2e8b57;
        color: white;
        padding: 16px 32px;
        font-weight: 700;
        border-radius: 14px;
        display: inline-block;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
        margin-bottom: 10px;
        font-size: 28px;
      }
      .subtitle {
        color: #475569;
        font-size: 16px;
        margin-bottom: 18px;
      }
      .gesture-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        justify-content: space-between;
      }
      .gesture-pill {
        background: #2e8b57;
        color: white;
        padding: 6px 12px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 14px;
      }
      .gesture-img {
        width: 72px;
        height: 72px;
        border-radius: 8px;
        object-fit: cover;
        border: 1px solid #cbd5e1;
      }
      .prediction-box {
        background: #f1f5f9;
        border-left: 5px solid #2e8b57;
        padding: 14px 18px;
        border-radius: 8px;
        font-size: 20px;
        font-weight: 700;
        color: #0f172a;
        margin-top: 10px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def fetch_backend_status(backend_url: str) -> tuple[dict | None, str | None]:
    """Query the backend /health endpoint for model and label status."""
    try:
        response = requests.get(f"{backend_url.rstrip('/')}/health", timeout=3)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def find_gesture_image(label: str) -> tuple[str | None, str | None]:
    """Return base64-encoded reference image and MIME subtype if found in images/."""
    if not IMAGES_DIR.exists():
        return None, None

    slug = label.replace(" ", "_").lower()
    mime_map = {
        ".jpg": "jpeg",
        ".jpeg": "jpeg",
        ".png": "png",
        ".webp": "webp",
    }
    for ext, mime in mime_map.items():
        candidate = IMAGES_DIR / f"{slug}{ext}"
        if candidate.exists():
            try:
                encoded = base64.b64encode(candidate.read_bytes()).decode("utf-8")
                return encoded, mime
            except OSError:
                return None, None
    return None, None


if "run_stream" not in st.session_state:
    st.session_state["run_stream"] = False

with st.sidebar:
    st.header("Settings")
    backend_url = st.text_input("Backend API URL", value=DEFAULT_BACKEND_URL)
    camera_index = st.number_input("Webcam Index", min_value=0, max_value=5, value=0, step=1)
    if st.button("Refresh Backend Status"):
        st.rerun()

backend_status, backend_error = fetch_backend_status(backend_url)

if backend_status:
    labels = backend_status.get("labels") or FALLBACK_GESTURES
    model_loaded = bool(backend_status.get("model_loaded", False))
    labels_source = backend_status.get("labels_source", "default")
    model_error = backend_status.get("error")
else:
    labels = FALLBACK_GESTURES
    model_loaded = False
    labels_source = "default"
    model_error = None

left_col, main_col = st.columns([1, 2.5], gap="large")

with left_col:
    st.subheader("Supported Gestures")
    if labels_source == "default":
        st.caption("Showing default gesture list (no trained labels.txt found yet).")
    elif labels_source == "data_directory":
        st.caption("Showing gesture classes found in backend/Data/.")
    else:
        st.caption("Loaded from trained labels.txt.")

    for lab in labels:
        safe_lab = html.escape(str(lab))
        img_b64, mime = find_gesture_image(lab)
        if img_b64 and mime:
            img_html = f"<img class='gesture-img' src='data:image/{mime};base64,{img_b64}' alt='{safe_lab}'/>"
        else:
            img_html = "<span style='color:#94a3b8;font-size:12px;'>No image</span>"

        st.markdown(
            f"""
            <div class="gesture-card">
              <span class="gesture-pill">{safe_lab}</span>
              <div>{img_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with main_col:
    st.markdown("<div style='text-align:center;'><span class='title-box'>Sign Language Detection System</span></div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center;' class='subtitle'>"
        "Detect hand gestures through your webcam and classify sign language gestures in real time."
        "</div>",
        unsafe_allow_html=True,
    )

    if backend_error:
        st.error(
            f"Backend server is not reachable at `{backend_url}`. "
            "Start the backend first using `python backend/main.py`."
        )
    elif not backend_status.get("detector_ready", True):
        st.error(
            backend_status.get("detector_error")
            or "Backend hand detector failed to initialize."
        )
    elif not model_loaded:
        st.warning(
            model_error
            or "Trained model (`backend/Model/keras_model.h5`) is missing. "
            "Hand detection works, but gesture classification requires training the model first."
        )

    btn_col1, btn_col2, _ = st.columns([1, 1, 2])
    with btn_col1:
        if st.button(
            "Start Camera",
            key="start_camera_btn",
            disabled=(
                st.session_state["run_stream"]
                or bool(backend_error)
                or (backend_status is not None and not backend_status.get("detector_ready", True))
            ),
            use_container_width=True,
        ):
            st.session_state["run_stream"] = True
            st.rerun()

    with btn_col2:
        if st.button(
            "Stop Camera",
            key="stop_camera_btn",
            disabled=not st.session_state["run_stream"],
            use_container_width=True,
        ):
            st.session_state["run_stream"] = False
            st.rerun()

    video_placeholder = st.empty()
    prediction_placeholder = st.empty()

    if not st.session_state["run_stream"]:
        idle_canvas = np.full((420, 640, 3), 240, dtype=np.uint8)
        cv2.putText(
            idle_canvas,
            "Camera is stopped. Click 'Start Camera' to begin.",
            (65, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (90, 100, 115),
            2,
        )
        video_placeholder.image(idle_canvas, channels="RGB")
        prediction_placeholder.markdown(
            "<div class='prediction-box'>Predicted Gesture: Waiting for camera...</div>",
            unsafe_allow_html=True,
        )
    else:
        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not cap.isOpened():
            st.error(
                f"Cannot open webcam (index {int(camera_index)}). "
                "Verify that a camera is connected and permissions are granted."
            )
            st.session_state["run_stream"] = False
            if st.button("Reset Camera Controls"):
                st.rerun()
        else:
            session = requests.Session()
            predict_endpoint = f"{backend_url.rstrip('/')}/predict"
            try:
                while st.session_state["run_stream"]:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        st.warning("Failed to read frame from webcam. Stopping stream.")
                        st.session_state["run_stream"] = False
                        break

                    ok, encoded = cv2.imencode(".jpg", frame)
                    if not ok:
                        continue

                    try:
                        resp = session.post(
                            predict_endpoint,
                            files={"frame": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                            timeout=5,
                        )
                        resp.raise_for_status()
                        result = resp.json()
                    except requests.RequestException as exc:
                        st.error(f"Lost connection to backend: {exc}")
                        st.session_state["run_stream"] = False
                        break

                    display_frame = frame.copy()
                    hand_detected = result.get("hand_detected", False)
                    bbox = result.get("bbox")
                    gesture = result.get("gesture")
                    confidence = result.get("confidence")
                    is_model_loaded = result.get("model_loaded", False)

                    if hand_detected and bbox:
                        x1, y1, x2, y2 = bbox
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (46, 139, 87), 3)

                        if is_model_loaded and gesture:
                            conf_pct = f" ({confidence * 100:.1f}%)" if confidence is not None else ""
                            label_text = f"{gesture}{conf_pct}"
                            label_y2 = max(36, y1)
                            label_y1 = label_y2 - 36
                            cv2.rectangle(display_frame, (x1, label_y1), (x2, label_y2), (46, 139, 87), -1)
                            cv2.putText(
                                display_frame,
                                label_text,
                                (x1 + 8, label_y2 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (255, 255, 255),
                                2,
                            )
                            pred_html = f"Predicted Gesture: {html.escape(str(gesture))}{conf_pct}"
                        else:
                            pred_html = "Hand detected, but no trained model is loaded."
                    else:
                        pred_html = "No hand detected in frame."

                    frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, channels="RGB")
                    prediction_placeholder.markdown(
                        f"<div class='prediction-box'>{pred_html}</div>",
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.03)
            finally:
                session.close()
                cap.release()
                st.session_state["run_stream"] = False
