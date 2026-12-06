"""Record a session of sign clips with a countdown before each one.

    python -m scripts.record --session s1 --notes "dark top, lamp light"

Each round records every sign 10 times in a row (3 rounds by default).
Saves landmarks (.npz) and video (.mp4) to data/<session>/<label>/.
Run again with the same session name to resume.

Keys: P pause, R redo last clip, Q quit.
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config
from bslr import capture

SIGNS = ["NOTHING", "ME", "YOU", "LOVE", "COFFEE", "TEA", "YES"]
ROUNDS = 3
REPS_PER_ROUND = 10
CLIP_SECONDS = 2.5
COUNTDOWN_SECONDS = 2.0
FIRST_COUNTDOWN_SECONDS = 3.0
LOW_TRACKING = 0.7
WINDOW = "BSL recorder"
HINTS = {"NOTHING": "Not a sign: rest, scratch, fix hair, shift about"}

_button = {"rect": None, "clicked": False}


def _on_mouse(event, x, y, flags, param):
    rect = _button["rect"]
    if event == cv2.EVENT_LBUTTONDOWN and rect:
        x1, y1, x2, y2 = rect
        _button["clicked"] = x1 <= x <= x2 and y1 <= y <= y2


def saved_numbers(folder, label):
    return sorted(int(p.stem.split("_")[-1]) for p in Path(folder).glob(f"{label}_*.npz")
                  if p.stem.split("_")[-1].isdigit())


def full_plan(rounds=ROUNDS):
    return [sign for _ in range(rounds) for sign in SIGNS for _ in range(REPS_PER_ROUND)]


def remaining_plan(session_dir, rounds=ROUNDS):
    plan = full_plan(rounds)
    for label in set(plan):
        for _ in range(min(len(saved_numbers(session_dir / label, label)), plan.count(label))):
            plan.remove(label)
    return plan


def show(frame, results, lines, big=None, recording=False, button=None,
         footer="P pause   R redo last   Q quit"):
    view = capture.mirrored_view(frame, results)
    h, w = view.shape[:2]
    s = h / 480
    if recording:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), (0, 0, 255), int(8 * s))
        capture.text(view, "REC", (w - int(90 * s), int(40 * s)), 1.0 * s, (0, 0, 255))
    for i, (line, color) in enumerate(lines):
        capture.text(view, line, (15, int((35 + 32 * i) * s)), 0.75 * s, color)
    if big:
        capture.centred(view, big, h // 2 + int(40 * s), 3 * s, (80, 255, 80), int(6 * s))

    _button["rect"] = None
    if button:
        bw, bh = int(220 * s), int(60 * s)
        x1, y1 = (w - bw) // 2, h - bh - int(50 * s)
        cv2.rectangle(view, (x1, y1), (x1 + bw, y1 + bh), (60, 180, 60), -1)
        capture.centred(view, button, y1 + int(40 * s), 1.0 * s, (255, 255, 255))
        _button["rect"] = (x1, y1, x1 + bw, y1 + bh)
    capture.text(view, footer, (15, h - int(15 * s)), 0.6 * s, (200, 200, 200), 1)
    cv2.imshow(WINDOW, view)


def wait_screen(cap, tracker, title, button):
    _button["clicked"] = False
    while True:
        ok, frame = cap.read()
        if not ok:
            return False
        results = capture.process(tracker, frame)
        body_ok = bool(results.pose_landmarks) and all(
            results.pose_landmarks.landmark[i].visibility > 0.5 for i in (11, 12, 23, 24))
        hands = (results.left_hand_landmarks is not None) + (results.right_hand_landmarks is not None)
        show(frame, results, [
            (title, (255, 255, 0)),
            ("Body: in frame" if body_ok else "Body: step back until shoulders and waist show",
             (80, 255, 80) if body_ok else (0, 0, 255)),
            (f"Hands tracked: {hands} of 2", (80, 255, 80) if hands == 2 else (0, 200, 255)),
        ], button=button, footer="Click the button or press Space   Q quit")
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return False
        if _button["clicked"] or key in (ord(" "), 13, ord("p")):
            return True


def run_phase(cap, tracker, seconds, lines, countdown=False, record=False):
    frames, video = [], []
    start = time.time()
    while (elapsed := time.time() - start) < seconds:
        ok, frame = cap.read()
        if not ok:
            return "quit", frames, video
        results = capture.process(tracker, frame)
        if record:
            frames.append((elapsed, *capture.extract(results)))
            video.append(frame)
        show(frame, results, lines, str(math.ceil(seconds - elapsed)) if countdown else None,
             recording=record)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return "quit", frames, video
        if not record and key == ord("r"):
            return "redo", frames, video
        if not record and key == ord("p"):
            if not wait_screen(cap, tracker, "PAUSED", "Resume"):
                return "quit", frames, video
            start = time.time()
    return None, frames, video


def save_clip(session, folder, label, frames, video, seconds, save_video):
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{label}_{max(saved_numbers(folder, label), default=-1) + 1:03d}"
    t, pose, left, right, face = zip(*frames)
    height, width = video[0].shape[:2]
    paths = [folder / f"{name}.npz"]
    np.savez_compressed(paths[0], t=np.array(t, dtype=np.float32), pose=np.stack(pose),
                        left_hand=np.stack(left), right_hand=np.stack(right), face=np.stack(face),
                        label=label, session=session, width=width, height=height)
    if save_video:
        fps = max(round(len(video) / seconds), 1)
        writer = cv2.VideoWriter(str(folder / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if writer.isOpened():
            for f in video:
                writer.write(f)
            writer.release()
            paths.append(folder / f"{name}.mp4")
    tracked = np.mean([not (np.isnan(l).all() and np.isnan(r).all()) for l, r in zip(left, right)])
    return name, paths, tracked


def log_session(session_dir, session, notes):
    session_dir.mkdir(parents=True, exist_ok=True)
    info_path = session_dir / "session_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {"session": session, "runs": []}
    info["runs"].append({"started": datetime.now().isoformat(timespec="seconds"),
                         "notes": notes, "camera_index": config.CAMERA_INDEX})
    info_path.write_text(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", required=True)
    parser.add_argument("--notes", default="", help="clothing, lighting, signer, anything unusual")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="rounds of 10 clips per sign")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    session_dir = Path(config.DATA_DIR) / args.session
    log_session(session_dir, args.session, args.notes)
    plan, total = remaining_plan(session_dir, args.rounds), len(full_plan(args.rounds))
    if not plan:
        print(f"Session {args.session} is already complete.")
        return

    cap = capture.open_camera()
    capture.open_window(WINDOW, cap)
    cv2.setMouseCallback(WINDOW, _on_mouse)
    last, first = None, True
    status = ("Get ready", (255, 255, 255))

    with capture.holistic() as tracker:
        if not wait_screen(cap, tracker, f"Session {args.session}: check framing, then Start", "Start"):
            plan = []
        while plan:
            label = plan[0]
            header = (f"Session {args.session}   clip {total - len(plan) + 1} of {total}", (200, 220, 255))
            hint = (HINTS.get(label, ""), (200, 200, 200))

            event, _, _ = run_phase(cap, tracker, FIRST_COUNTDOWN_SECONDS if first else COUNTDOWN_SECONDS,
                                    [header, status, (f"NEXT: {label}", (255, 255, 0)), hint], countdown=True)
            first = False
            if event == "quit":
                break
            if event == "redo":
                if last:
                    for p in last[1]:
                        p.unlink(missing_ok=True)
                    plan.insert(0, last[0])
                    status = (f"Deleted last {last[0]} clip - redo it now", (0, 200, 255))
                    last = None
                continue

            event, frames, video = run_phase(cap, tracker, CLIP_SECONDS,
                                             [header, (f"SIGN: {label}", (0, 0, 255)), hint], record=True)
            if event == "quit":
                break
            if not frames:
                continue
            name, paths, tracked = save_clip(args.session, session_dir / label, label, frames, video,
                                             CLIP_SECONDS, not args.no_video)
            plan.pop(0)
            last = (label, paths)
            low = label != "NOTHING" and tracked < LOW_TRACKING
            status = (f"Saved {name} - hands tracked {tracked:.0%}" + (", press R to redo" if low else ""),
                      (0, 0, 255) if low else (80, 255, 80))

    capture.close(cap)
    done = total - len(remaining_plan(session_dir, args.rounds))
    print(f"Session {args.session}: {done} of {total} clips recorded in {session_dir}")


if __name__ == "__main__":
    main()
