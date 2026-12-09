"""Real-time gesture-controlled camera application with live OpenCV filters."""

from __future__ import annotations

import math
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np

from filters import FILTER_NAMES, apply_filter, get_filter_name

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "result"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

COUNTDOWN_SECONDS = 3.0
CAPTURE_COOLDOWN_SECONDS = 2.0
SAVED_BANNER_SECONDS = 1.5
FILTER_STABILITY_FRAMES = 3

# Standard MediaPipe 21-landmark hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)


def ensure_hand_landmarker_model(model_path: Path = MODEL_PATH) -> Path:
    """Download the official MediaPipe HandLandmarker task file if missing."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe HandLandmarker model to {model_path}...")
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    print("Model download complete.")
    return model_path


def _distance_2d(lm_a, lm_b) -> float:
    """Compute 2D Euclidean distance between two normalized landmarks."""
    return math.hypot(lm_a.x - lm_b.x, lm_a.y - lm_b.y)


def count_raised_fingers(landmarks: Sequence) -> int:
    """Count raised fingers (0-5) from 21 normalized hand landmarks."""
    count = 0

    # Thumb: compare tip (4) vs IP joint (3) distance from pinky MCP (17)
    if _distance_2d(landmarks[4], landmarks[17]) > _distance_2d(landmarks[3], landmarks[17]) * 1.15:
        count += 1

    # Index (8 vs 6), Middle (12 vs 10), Ring (16 vs 14), Pinky (20 vs 18)
    finger_tips = (8, 12, 16, 20)
    finger_pips = (6, 10, 14, 18)
    for tip_idx, pip_idx in zip(finger_tips, finger_pips):
        if landmarks[tip_idx].y < landmarks[pip_idx].y:
            count += 1

    return count


def is_ok_gesture(landmarks: Sequence) -> bool:
    """Detect the 'OK' pose (thumb & index pinched, other 3 fingers extended)."""
    palm_size = _distance_2d(landmarks[0], landmarks[9])
    if palm_size <= 1e-6:
        return False

    thumb_index_dist = _distance_2d(landmarks[4], landmarks[8])
    is_pinched = thumb_index_dist < (palm_size * 0.38)

    other_fingers_up = (
        landmarks[12].y < landmarks[10].y
        and landmarks[16].y < landmarks[14].y
        and landmarks[20].y < landmarks[18].y
    )
    return is_pinched and other_fingers_up


def is_shutter_pose(landmarks: Sequence) -> bool:
    """Return True if the hand shows a Fist (0 fingers) or 'OK' pose."""
    return count_raised_fingers(landmarks) == 0 or is_ok_gesture(landmarks)


def draw_hand_landmarks(
    frame: np.ndarray,
    landmarks: Sequence,
    hand_label: str,
    gesture_text: str,
) -> None:
    """Draw 21 hand landmarks, skeleton lines, and label onto the display frame."""
    height, width = frame.shape[:2]
    points = [
        (
            min(max(int(lm.x * width), 0), width - 1),
            min(max(int(lm.y * height), 0), height - 1),
        )
        for lm in landmarks
    ]

    line_color = (0, 220, 120) if hand_label == "Left" else (255, 180, 0)

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(frame, points[start_idx], points[end_idx], line_color, 2, cv2.LINE_AA)

    for idx, pt in enumerate(points):
        radius = 5 if idx in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame, pt, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, radius, (0, 0, 0), 1, cv2.LINE_AA)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    label_pos = (max(10, min(xs)), max(25, min(ys) - 12))
    cv2.putText(
        frame,
        f"{hand_label}: {gesture_text}",
        label_pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{hand_label}: {gesture_text}",
        label_pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        line_color,
        2,
        cv2.LINE_AA,
    )


def draw_ui_overlay(
    frame: np.ndarray,
    active_filter: int,
    countdown_remaining: float | None,
    saved_message: str | None,
) -> None:
    """Draw status bar, filter legend, countdown timer, and save notification."""
    height, width = frame.shape[:2]

    # Top status bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 64), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    is_locked = countdown_remaining is not None and countdown_remaining > 0
    lock_suffix = " [LOCKED]" if is_locked else ""
    filter_title = f"Filter [{active_filter}]: {get_filter_name(active_filter)}{lock_suffix}"
    cv2.putText(
        frame,
        filter_title,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255) if is_locked else (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    subtitle = (
        "Filter locked during countdown - pose freely!"
        if is_locked
        else "Left: 1-5 fingers (Filter) | Right: Fist / OK (3s Shutter) | Q/ESC: Quit"
    )
    cv2.putText(
        frame,
        subtitle,
        (16, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )

    # Bottom filter legend
    legend_text = "  ".join(f"[{k}] {v}" for k, v in FILTER_NAMES.items())
    cv2.putText(
        frame,
        legend_text,
        (16, height - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # Center countdown display
    if countdown_remaining is not None and countdown_remaining > 0:
        count_num = str(math.ceil(countdown_remaining))
        text_size, _ = cv2.getTextSize(count_num, cv2.FONT_HERSHEY_SIMPLEX, 4.5, 10)
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2
        cv2.putText(
            frame,
            count_num,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            4.5,
            (0, 0, 0),
            16,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            count_num,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            4.5,
            (0, 255, 255),
            8,
            cv2.LINE_AA,
        )

    # Saved confirmation banner
    if saved_message:
        cv2.putText(
            frame,
            saved_message,
            (16, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            saved_message,
            (16, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )


def save_clean_capture(clean_frame: np.ndarray, output_dir: Path = RESULT_DIR) -> Path:
    """Save the filtered frame (without UI/landmarks) with a timestamp filename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    output_path = output_dir / f"capture_{timestamp}.jpg"
    cv2.imwrite(str(output_path), clean_frame)
    return output_path


def main() -> None:
    """Run the real-time gesture-controlled camera and filter application."""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ensure_hand_landmarker_model()

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam (device 0).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    active_filter = 1
    pending_filter: int | None = None
    pending_filter_frames = 0

    countdown_start: float | None = None
    last_capture_time = 0.0
    saved_banner_until = 0.0
    saved_message: str | None = None

    start_time = time.monotonic()
    last_timestamp_ms = -1

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, raw_frame = cap.read()
            if not ret:
                break

            # Mirror horizontally so Left/Right match user's perspective
            mirrored_frame = cv2.flip(raw_frame, 1)

            # MediaPipe expects RGB SRGB image and strictly increasing timestamp_ms
            rgb_frame = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            detected_hands: list[tuple[Sequence, str, str]] = []
            now = time.monotonic()
            filter_locked = countdown_start is not None

            if detection_result.hand_landmarks and detection_result.handedness:
                for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                    hand_label = detection_result.handedness[idx][0].category_name
                    finger_count = count_raised_fingers(hand_landmarks)

                    if hand_label == "Left":
                        if filter_locked:
                            gesture_text = f"{finger_count} finger(s) [Locked]"
                            pending_filter = None
                            pending_filter_frames = 0
                        else:
                            gesture_text = f"{finger_count} finger(s)"
                            if 1 <= finger_count <= 5:
                                if pending_filter == finger_count:
                                    pending_filter_frames += 1
                                else:
                                    pending_filter = finger_count
                                    pending_filter_frames = 1

                                if pending_filter_frames >= FILTER_STABILITY_FRAMES:
                                    active_filter = finger_count
                            else:
                                pending_filter = None
                                pending_filter_frames = 0

                    elif hand_label == "Right":
                        if is_ok_gesture(hand_landmarks):
                            gesture_text = "OK (Shutter)"
                            shutter_triggered = True
                        elif finger_count == 0:
                            gesture_text = "Fist (Shutter)"
                            shutter_triggered = True
                        else:
                            gesture_text = f"{finger_count} finger(s)"
                            shutter_triggered = False

                        if (
                            shutter_triggered
                            and countdown_start is None
                            and (now - last_capture_time) >= CAPTURE_COOLDOWN_SECONDS
                        ):
                            countdown_start = now
                            filter_locked = True
                            pending_filter = None
                            pending_filter_frames = 0
                    else:
                        gesture_text = f"{finger_count} finger(s)"

                    detected_hands.append((hand_landmarks, hand_label, gesture_text))

            # Apply ONLY the camera filter to create the clean capture frame
            clean_filtered_frame = apply_filter(mirrored_frame, active_filter)

            # Handle 3-second countdown and clean capture
            countdown_remaining: float | None = None
            if countdown_start is not None:
                elapsed = now - countdown_start
                if elapsed >= COUNTDOWN_SECONDS:
                    saved_path = save_clean_capture(clean_filtered_frame)
                    print(f"Saved clean capture: {saved_path}")
                    countdown_start = None
                    last_capture_time = now
                    saved_banner_until = now + SAVED_BANNER_SECONDS
                    saved_message = f"Saved: {saved_path.name}"
                else:
                    countdown_remaining = COUNTDOWN_SECONDS - elapsed

            active_saved_msg = saved_message if now < saved_banner_until else None

            # Draw landmarks and UI ONLY on the display copy
            display_frame = clean_filtered_frame.copy()
            for hand_landmarks, hand_label, gesture_text in detected_hands:
                draw_hand_landmarks(display_frame, hand_landmarks, hand_label, gesture_text)

            draw_ui_overlay(display_frame, active_filter, countdown_remaining, active_saved_msg)

            cv2.imshow("Gesture Cam & Filters", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
