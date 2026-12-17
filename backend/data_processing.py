from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
import cv2
from cvzone.HandTrackingModule import HandDetector

from detection import DATA_DIR, extract_hand_image


def collect_gesture_images(gesture_name: str, camera_index: int = 0, max_images: int = 0) -> None:
    """Capture cropped hand gesture samples from the webcam and save them to Data/<gesture_name>."""
    clean_name = gesture_name.strip()
    if not clean_name:
        raise ValueError("Gesture name cannot be empty.")

    output_dir = DATA_DIR / clean_name
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened() and os.name == "nt":
        cap.release()
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open webcam at index {camera_index}. Check camera connection and permissions."
        )

    detector = HandDetector(maxHands=1, detectionCon=0.7)
    counter = len(list(output_dir.glob("*.jpg")))

    print(f"Saving samples to: {output_dir}")
    print("Controls: Press 's' to save a hand sample, 'q' to quit.")

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                print("Warning: Failed to read frame from webcam.")
                break

            display_frame = frame.copy()
            hands, _ = detector.findHands(frame, draw=True)
            img_white = None

            if hands:
                img_white, bbox = extract_hand_image(frame, hands[0]["bbox"])
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                if img_white is not None:
                    cv2.imshow("Hand Crop (300x300)", img_white)

            cv2.putText(
                display_frame,
                f"Gesture: {clean_name} | Saved: {counter}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 0),
                2,
            )
            cv2.imshow("Data Collection - Press 's' to Save, 'q' to Quit", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if img_white is None:
                    print("No hand detected. Position your hand clearly in front of the camera.")
                else:
                    counter += 1
                    filename = output_dir / f"Image_{int(time.time() * 1000)}.jpg"
                    cv2.imwrite(str(filename), img_white)
                    print(f"Saved {filename.name} (total: {counter})")
                    if max_images > 0 and counter >= max_images:
                        print(f"Reached target count of {max_images} images.")
                        break
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect sign language hand gesture images.")
    parser.add_argument("--gesture", type=str, help="Name of the gesture class (e.g., Hello)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--max-images", type=int, default=0, help="Stop automatically after N images")
    args = parser.parse_args()

    gesture = args.gesture or input("Enter the gesture name (e.g., Hello): ").strip()
    try:
        collect_gesture_images(gesture, camera_index=args.camera, max_images=args.max_images)
    except Exception as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()
