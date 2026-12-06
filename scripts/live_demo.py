"""Live webcam demo: recognises signs and shows the English sentence.

    python -m scripts.live_demo

Rest your hands briefly between signs. Keys: C clear, D details, Q quit.
"""

import time

import cv2

import config
from bslr import capture, model
from bslr.recognizer import SignRecognizer, match_phrase

WINDOW = "BSL live demo"
RESULT_SECONDS = 4.0


def main():
    net, scale, labels = model.load()
    recognizer = SignRecognizer(net, scale, labels)
    cap = capture.open_camera()
    capture.open_window(WINDOW, cap)

    signs, result, result_until, details = [], "", 0.0, False
    with capture.holistic() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            results = capture.process(tracker, frame)
            h, w = frame.shape[:2]

            sign = recognizer.update(now, capture.extract(results), w, h)
            if sign:
                signs.append(sign)
                phrase = match_phrase(signs)
                if phrase:
                    result, result_until = phrase, now + RESULT_SECONDS
                    signs.clear()
            if signs and now - recognizer.last_accept > config.SEQUENCE_TIMEOUT:
                signs.clear()

            view = capture.mirrored_view(frame, results)
            s = view.shape[0] / 480
            seeing = recognizer.seeing
            if seeing != "NOTHING":
                seeing += f"  ({recognizer.confidence:.0%})"
            capture.text(view, f"Seeing: {seeing}", (15, int(35 * s)), 0.8 * s, (255, 255, 0))
            capture.text(view, "Signs: " + (" ".join(signs) or "-"), (15, int(69 * s)), 0.8 * s)
            if details:
                top = ", ".join(f"{l} {p:.0%}" for l, p in recognizer.top)
                capture.text(view, f"Top guesses: {top}", (15, int(120 * s)), 0.6 * s, (200, 220, 255), 1)
            if now < result_until:
                capture.centred(view, result, view.shape[0] - int(70 * s), 1.6 * s, (80, 255, 80), int(4 * s))
            capture.text(view, "Rest briefly between signs   C clear   D details   Q quit",
                         (15, view.shape[0] - int(15 * s)), 0.6 * s, (200, 200, 200), 1)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                signs.clear()
                result_until = 0.0
            if key == ord("d"):
                details = not details

    capture.close(cap)


if __name__ == "__main__":
    main()
