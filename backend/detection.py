from __future__ import annotations

from pathlib import Path
import math
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
import tensorflow as tf


BACKEND_DIR = Path(__file__).resolve().parent
MODEL_DIR = BACKEND_DIR / "Model"
DATA_DIR = BACKEND_DIR / "Data"
DEFAULT_MODEL_PATH = MODEL_DIR / "keras_model.h5"
DEFAULT_LABELS_PATH = MODEL_DIR / "labels.txt"

DEFAULT_GESTURES = [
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


def load_labels(labels_path: Path = DEFAULT_LABELS_PATH, data_dir: Path = DATA_DIR) -> tuple[list[str], str]:
    """Load gesture labels from labels.txt, Data subfolders, or defaults."""
    if labels_path.exists():
        raw_lines = labels_path.read_text(encoding="utf-8").splitlines()
        parsed = []
        for line in raw_lines:
            text = line.strip()
            if not text:
                continue
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                parsed.append(parts[1])
            else:
                parsed.append(text)
        if parsed:
            return parsed, "labels_file"

    if data_dir.exists():
        folders = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])
        if folders:
            return folders, "data_directory"

    return list(DEFAULT_GESTURES), "default"


def extract_hand_image(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    img_size: int = 300,
    offset: int = 20,
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    """Crop the detected hand region and center-pad it onto a square white canvas."""
    if frame is None or frame.size == 0:
        return None, None

    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = bbox

    x1 = max(0, int(x) - offset)
    y1 = max(0, int(y) - offset)
    x2 = min(frame_w, int(x + w) + offset)
    y2 = min(frame_h, int(y + h) + offset)

    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w <= 0 or crop_h <= 0:
        return None, None

    img_crop = frame[y1:y2, x1:x2]
    if img_crop.size == 0:
        return None, None

    img_white = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    aspect_ratio = crop_h / crop_w

    if aspect_ratio > 1:
        scale = img_size / crop_h
        w_cal = max(1, min(img_size, math.ceil(scale * crop_w)))
        img_resize = cv2.resize(img_crop, (w_cal, img_size))
        w_gap = (img_size - w_cal) // 2
        img_white[:, w_gap : w_gap + w_cal] = img_resize
    else:
        scale = img_size / crop_w
        h_cal = max(1, min(img_size, math.ceil(scale * crop_h)))
        img_resize = cv2.resize(img_crop, (img_size, h_cal))
        h_gap = (img_size - h_cal) // 2
        img_white[h_gap : h_gap + h_cal, :] = img_resize

    return img_white, (x1, y1, x2, y2)


class SignLanguageDetector:
    """Handles MediaPipe/cvzone hand detection and Keras gesture classification."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        labels_path: Path = DEFAULT_LABELS_PATH,
        data_dir: Path = DATA_DIR,
        input_size: int = 224,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.data_dir = Path(data_dir)
        self.input_size = input_size

        self.detector = None
        self.detector_error = None
        try:
            self.detector = HandDetector(maxHands=1, detectionCon=0.7)
        except Exception as exc:
            self.detector_error = f"Failed to initialize hand detector: {exc}"

        self.model = None
        self.model_loaded = False
        self.model_error = None
        self.labels, self.labels_source = load_labels(self.labels_path, self.data_dir)

        self.reload_model()

    def reload_model(self) -> None:
        """Load or reload the trained Keras model and labels if available."""
        self.labels, self.labels_source = load_labels(self.labels_path, self.data_dir)
        self.model = None
        self.model_loaded = False
        self.model_error = None

        if not self.model_path.exists():
            self.model_error = (
                f"Trained model not found at '{self.model_path}'. "
                "Add gesture images to 'backend/Data/<GestureName>/' and run 'python train_model.py'."
            )
            return

        if not self.labels_path.exists():
            self.model_error = (
                f"Labels file not found at '{self.labels_path}'. "
                "Run 'python train_model.py' to generate both the model and labels."
            )
            return

        try:
            self.model = tf.keras.models.load_model(str(self.model_path), compile=False)
            input_shape = getattr(self.model, "input_shape", None)
            if isinstance(input_shape, tuple) and len(input_shape) == 4:
                height, width = input_shape[1], input_shape[2]
                if isinstance(height, int) and isinstance(width, int) and height == width and height > 0:
                    self.input_size = height
            self.model_loaded = True
        except Exception as exc:
            self.model_error = f"Failed to load trained model: {exc}"

    def get_status(self) -> dict:
        """Return current backend model and gesture configuration status."""
        return {
            "detector_ready": self.detector is not None,
            "detector_error": self.detector_error,
            "model_loaded": self.model_loaded,
            "model_path": str(self.model_path),
            "labels_path": str(self.labels_path),
            "labels_source": self.labels_source,
            "labels": self.labels,
            "error": self.detector_error or self.model_error,
        }

    def predict_frame(self, frame: np.ndarray) -> dict:
        """Detect a hand in the BGR frame and classify the gesture if the model is loaded."""
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame received for prediction.")

        if self.detector is None:
            raise RuntimeError(self.detector_error or "Hand detector is not initialized.")

        hands, _ = self.detector.findHands(frame, draw=False)
        if not hands:
            return {
                "hand_detected": False,
                "bbox": None,
                "gesture": None,
                "confidence": None,
                "model_loaded": self.model_loaded,
                "message": "No hand detected" if self.model_loaded else self.model_error,
            }

        hand = hands[0]
        img_white, clamped_bbox = extract_hand_image(frame, hand["bbox"])
        if img_white is None or clamped_bbox is None:
            return {
                "hand_detected": False,
                "bbox": None,
                "gesture": None,
                "confidence": None,
                "model_loaded": self.model_loaded,
                "message": "Hand bounding box out of bounds",
            }

        if not self.model_loaded or self.model is None:
            return {
                "hand_detected": True,
                "bbox": list(clamped_bbox),
                "gesture": None,
                "confidence": None,
                "model_loaded": False,
                "message": self.model_error,
            }

        img_rgb = cv2.cvtColor(img_white, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (self.input_size, self.input_size))
        normalized = (img_resized.astype(np.float32) / 127.5) - 1.0
        batch = np.expand_dims(normalized, axis=0)

        predictions = self.model.predict(batch, verbose=0)[0]
        index = int(np.argmax(predictions))
        confidence = float(predictions[index])
        gesture = self.labels[index] if 0 <= index < len(self.labels) else "Unknown"

        return {
            "hand_detected": True,
            "bbox": list(clamped_bbox),
            "gesture": gesture,
            "confidence": round(confidence, 4),
            "model_loaded": True,
            "message": "Prediction successful",
        }
