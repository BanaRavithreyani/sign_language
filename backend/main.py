import os
import threading
import cv2
import numpy as np
from flask import Flask, jsonify, request

from detection import SignLanguageDetector

app = Flask(__name__)
detector = SignLanguageDetector()
detector_lock = threading.Lock()


@app.route("/health", methods=["GET"])
def health():
    """Return backend service health and model availability."""
    with detector_lock:
        status = detector.get_status()
    return jsonify({"status": "ok", **status}), 200


@app.route("/gestures", methods=["GET"])
def gestures():
    """Return supported gesture labels and their source."""
    with detector_lock:
        status = detector.get_status()
    return (
        jsonify(
            {
                "gestures": status["labels"],
                "labels_source": status["labels_source"],
                "model_loaded": status["model_loaded"],
                "error": status["error"],
            }
        ),
        200,
    )


@app.route("/reload", methods=["POST"])
def reload_model():
    """Reload the Keras model and labels from disk."""
    with detector_lock:
        detector.reload_model()
        status = detector.get_status()
    return jsonify({"status": "reloaded", **status}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """Decode an uploaded image frame and return hand detection and gesture prediction."""
    if "frame" in request.files:
        raw_bytes = request.files["frame"].read()
    elif request.data:
        raw_bytes = request.data
    else:
        return jsonify({"error": "No image frame provided in request."}), 400

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image data; could not decode frame."}), 400

    try:
        with detector_lock:
            result = detector.predict_frame(frame)
        return jsonify(result), 200
    except Exception as exc:
        return jsonify({"error": f"Prediction error: {exc}"}), 500


if __name__ == "__main__":
    host = os.environ.get("BACKEND_HOST", "127.0.0.1")
    port = int(os.environ.get("BACKEND_PORT", "8000"))
    app.run(host=host, port=port, debug=False)
