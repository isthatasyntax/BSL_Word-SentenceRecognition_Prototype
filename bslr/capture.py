import os

import cv2
import mediapipe as mp
import numpy as np

import config

holistic_solution = mp.solutions.holistic
_draw = mp.solutions.drawing_utils


def open_camera(index=config.CAMERA_INDEX, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT):
    # DirectShow handles the resolution request better on Windows
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Set CAMERA_INDEX in config.py.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def frame_size(cap):
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def holistic():
    return holistic_solution.Holistic(model_complexity=1, min_detection_confidence=0.5,
                                      min_tracking_confidence=0.5)


def process(tracker, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    return tracker.process(rgb)


def _to_array(landmarks, n, with_visibility=False):
    out = np.full((n, 4 if with_visibility else 3), np.nan, dtype=np.float32)
    if landmarks is not None:
        for i, p in enumerate(landmarks.landmark[:n]):
            out[i, :3] = (p.x, p.y, p.z)
            if with_visibility:
                out[i, 3] = p.visibility
    return out


def extract(results):
    # frame must be unmirrored so left/right match the signer's own hands
    return (_to_array(results.pose_landmarks, 33, with_visibility=True),
            _to_array(results.left_hand_landmarks, 21),
            _to_array(results.right_hand_landmarks, 21),
            _to_array(results.face_landmarks, 468))


def mirrored_view(frame, results):
    # mirrored for display only
    view = frame.copy()
    _draw.draw_landmarks(view, results.pose_landmarks, holistic_solution.POSE_CONNECTIONS)
    _draw.draw_landmarks(view, results.left_hand_landmarks, holistic_solution.HAND_CONNECTIONS)
    _draw.draw_landmarks(view, results.right_hand_landmarks, holistic_solution.HAND_CONNECTIONS)
    return cv2.flip(view, 1)


def text(img, s, pos, scale=0.7, color=(255, 255, 255), thickness=2):
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def centred(img, s, y, scale, color, thickness=2):
    width = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
    text(img, s, ((img.shape[1] - width) // 2, y), scale, color, thickness)


def open_window(name, cap):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, *frame_size(cap))


def close(cap):
    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)
