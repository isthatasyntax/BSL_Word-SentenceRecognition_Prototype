"""Timed live test of whole sentences, scored and logged.

    python -m scripts.live_test --signer signer1 --conditions "dark top, daylight"

Shows a sentence, counts down 3-2-1, records what the live recogniser accepts,
then moves on to the next sentence automatically. Every attempt is written to
logs/live_test/ straight away.

Keys: Space start / skip wait, P pause, R redo last attempt, D details, Q quit.
"""

import argparse
import math
import random
import time
from datetime import datetime

import cv2
import pandas as pd

import config
from bslr import capture, model
from bslr.recognizer import SignRecognizer, match_phrase
from bslr.scoring import align
from scripts.summarize_live_test import print_summary

SENTENCES = [
    (("ME", "LOVE", "YOU"), "I love you"),
    (("YOU", "LOVE", "COFFEE"), "Do you love coffee?"),
    (("YOU", "LOVE", "TEA"), "Do you love tea?"),
    (("ME", "LOVE", "TEA"), "I love tea"),
    (("ME", "LOVE", "COFFEE"), "I love coffee"),
]
COUNTDOWN = 3.0
MAX_ATTEMPT = 15.0
END_AFTER_IDLE = 2.5          # once enough signs are in
END_AFTER_IDLE_SHORT = 5.0    # when signs are missing
RESULT_SECONDS = 3.0
WINDOW = "BSL live test"
LOG_DIR = config.LOG_DIR / "live_test"


class Log:
    def __init__(self, signer):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.attempts_path = LOG_DIR / f"{stamp}_{signer}_attempts.csv"
        self.signs_path = LOG_DIR / f"{stamp}_{signer}_signs.csv"
        self.attempts, self.signs = [], []

    def add(self, attempt, signs):
        self.attempts.append(attempt)
        self.signs += signs
        self.save()

    def pop(self):
        last = self.attempts.pop()
        self.signs = [s for s in self.signs if s["attempt"] != last["attempt"]]
        self.save()
        return last

    def save(self):
        pd.DataFrame(self.attempts).to_csv(self.attempts_path, index=False)
        pd.DataFrame(self.signs).to_csv(self.signs_path, index=False)

    def scores(self):
        per = {english: [0, 0] for _, english in SENTENCES}
        for a in self.attempts:
            per[a["target_english"]][0] += a["correct"]
            per[a["target_english"]][1] += 1
        return per, sum(c for c, _ in per.values()), len(self.attempts)


def score_attempt(index, target, english, got, sign_rows, started, now, ended_by, args):
    sub, ins, dele, pairs = align(list(target), got)
    phrase = match_phrase(got)
    return {
        "attempt": index + 1, "signer": args.signer, "conditions": args.conditions,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_english": english, "target": " ".join(target), "recognised": " ".join(got),
        "correct": tuple(got) == tuple(target), "phrase_shown": phrase,
        "phrase_correct": phrase == english,
        "substitutions": sub, "insertions": ins, "deletions": dele,
        "alignment": " | ".join(f"{a}>{b}" for a, b in pairs),
        "duration_s": round(now - started, 2), "ended_by": ended_by,
        "confidence": config.CONFIDENCE, "stable_predictions": config.STABLE_PREDICTIONS,
    }


def draw(frame, results, state, log, plan, index, now, paused, details_line):
    view = capture.mirrored_view(frame, results)
    h, w = view.shape[:2]
    s = h / 480
    white, yellow, green, red, grey = (255, 255, 255), (0, 255, 255), (80, 255, 80), (80, 80, 255), (200, 200, 200)
    per, correct, done = log.scores()

    overall = f"Overall: {correct}/{done}" + (f" ({correct / done:.0%})" if done else "")
    if index < len(plan):
        english = plan[index][1]
        capture.text(view, f"Attempt {index + 1}/{len(plan)}   ({english}: {per[english][1] + 1}/"
                     f"{plan.count(plan[index])})", (15, int(30 * s)), 0.65 * s)
    capture.text(view, overall, (15, int(58 * s)), 0.65 * s, yellow)
    for i, (_, e) in enumerate(SENTENCES):
        c, n = per[e]
        line = f"{e}: {c}/{n}"
        width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, 1)[0][0]
        capture.text(view, line, (w - width - 15, int((30 + 22 * i) * s)), 0.5 * s, grey, 1)

    mode = state["mode"]
    if mode == "done":
        capture.centred(view, "Test finished", int(h * 0.45), 1.4 * s, green, int(3 * s))
        capture.centred(view, overall, int(h * 0.45 + 50 * s), 0.9 * s, yellow)
    else:
        target, english = plan[index]
        if mode == "ready":
            capture.centred(view, f"Sign: {english}", int(h * 0.42), 1.3 * s, white, int(3 * s))
            capture.centred(view, " ".join(target), int(h * 0.42 + 45 * s), 0.9 * s, grey)
            capture.centred(view, "Press SPACE when ready", int(h * 0.42 + 90 * s), 0.8 * s, yellow)
        elif mode == "countdown":
            capture.centred(view, f"Get ready: {english}", int(h * 0.25), 0.9 * s, white)
            capture.centred(view, str(math.ceil(COUNTDOWN - (now - state['t0']))), int(h * 0.55),
                            4.0 * s, yellow, int(8 * s))
        elif mode == "signing":
            capture.centred(view, f"GO - {english}", int(h * 0.25), 0.9 * s, green)
            capture.centred(view, "Signs: " + (" ".join(state["signs"]) or "-"), int(h * 0.78), 1.0 * s, white)
        elif mode == "result":
            last = state["last"]
            capture.centred(view, "CORRECT" if last["correct"] else "WRONG", int(h * 0.42), 1.8 * s,
                            green if last["correct"] else red, int(4 * s))
            capture.centred(view, "Got: " + (last["recognised"] or "(nothing)"), int(h * 0.42 + 50 * s),
                            0.8 * s, white)
            wait = "PAUSED - SPACE next" if paused else \
                f"Next in {max(0, RESULT_SECONDS - (now - state['t_result'])):.0f}s"
            capture.centred(view, wait + "   R redo", int(h * 0.42 + 100 * s), 0.7 * s, yellow)
    if details_line:
        capture.text(view, details_line, (15, int(112 * s)), 0.55 * s, (200, 220, 255), 1)
    capture.text(view, "SPACE start   P pause   R redo   D details   Q quit",
                 (15, h - int(12 * s)), 0.55 * s, grey, 1)
    cv2.imshow(WINDOW, view)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--signer", default="signer1")
    parser.add_argument("--conditions", default="")
    parser.add_argument("--trials", type=int, default=10, help="attempts per sentence (5 sentences)")
    parser.add_argument("--in-order", action="store_true", help="do not shuffle the attempts")
    args = parser.parse_args()

    net, scale, labels = model.load()
    recognizer = SignRecognizer(net, scale, labels)
    plan = [s for s in SENTENCES for _ in range(args.trials)]
    if not args.in_order:
        random.shuffle(plan)
    log, index, state = Log(args.signer), 0, {"mode": "ready"}
    paused, details = False, False
    print(f"Logging to {log.attempts_path}")

    cap = capture.open_camera()
    capture.open_window(WINDOW, cap)
    with capture.holistic() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            results = capture.process(tracker, frame)
            h, w = frame.shape[:2]

            if state["mode"] == "countdown" and now - state["t0"] >= COUNTDOWN:
                recognizer.reset()
                state = {"mode": "signing", "t0": now, "signs": [], "rows": []}

            sign = recognizer.update(now, capture.extract(results), w, h)
            if sign and state["mode"] == "signing":
                state["signs"].append(sign)
                state["rows"].append({"attempt": index + 1, "target": " ".join(plan[index][0]),
                                      "position": len(state["signs"]), "sign": sign,
                                      "confidence": round(recognizer.confidence, 3),
                                      "seconds_after_go": round(now - state["t0"], 2)})

            def finish(reason):
                target, english = plan[index]
                attempt = score_attempt(index, target, english, state["signs"], state["rows"],
                                        state["t0"], now, reason, args)
                log.add(attempt, state["rows"])
                print(f"[{'OK ' if attempt['correct'] else 'BAD'}] {index + 1:2d}/{len(plan)}  "
                      f"{attempt['target']:<18} got: {attempt['recognised'] or '-'}")
                return {"mode": "result", "last": attempt, "t_result": now}

            if state["mode"] == "signing":
                idle = now - recognizer.last_accept
                if now - state["t0"] >= MAX_ATTEMPT:
                    state = finish("time limit")
                elif len(state["signs"]) >= len(plan[index][0]) and idle >= END_AFTER_IDLE:
                    state = finish("auto")
                elif state["signs"] and idle >= END_AFTER_IDLE_SHORT:
                    state = finish("auto (signs missing)")

            if state["mode"] == "result" and not paused and now - state["t_result"] >= RESULT_SECONDS:
                index += 1
                state = {"mode": "done"} if index >= len(plan) else {"mode": "countdown", "t0": now}

            details_line = ""
            if details:
                details_line = f"Seeing: {recognizer.seeing}   top: " + \
                    ", ".join(f"{l} {p:.0%}" for l, p in recognizer.top)
            draw(frame, results, state, log, plan, index, now, paused, details_line)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                details = not details
            if key == ord("p"):
                paused = not paused
                if paused and state["mode"] == "countdown":
                    state = {"mode": "ready"}
            if key == ord(" "):
                if state["mode"] == "ready":
                    state = {"mode": "countdown", "t0": now}
                elif state["mode"] == "signing":
                    state = finish("space")
                elif state["mode"] == "result":
                    index += 1
                    state = {"mode": "done"} if index >= len(plan) else {"mode": "countdown", "t0": now}
            if key == ord("r") and state["mode"] in ("result", "ready", "countdown", "done") and log.attempts:
                index = log.pop()["attempt"] - 1
                state = {"mode": "ready"} if paused else {"mode": "countdown", "t0": now}

    capture.close(cap)
    if log.attempts:
        print("\n--- Your score ---")
        print_summary(pd.DataFrame(log.attempts))
        print(f"\nLog saved to {log.attempts_path}")


if __name__ == "__main__":
    main()
