from collections import deque

import numpy as np

import config
from bslr import features


def match_phrase(signs, phrases=config.PHRASES):
    for pattern in sorted(phrases, key=len, reverse=True):
        if len(signs) >= len(pattern) and tuple(signs[-len(pattern):]) == pattern:
            return phrases[pattern]
    return ""


class SignRecognizer:
    def __init__(self, model, scale, labels):
        self.model, self.scale, self.labels = model, scale, labels
        self.buffer = deque()
        self.recent = deque(maxlen=config.STABLE_PREDICTIONS)
        self.blocked = None
        self.last_accept = 0.0
        self.frame_count = 0
        self.seeing, self.confidence, self.top = "NOTHING", 0.0, []

    def reset(self):
        self.buffer.clear()
        self.recent.clear()
        self.blocked, self.last_accept = None, 0.0

    def predict(self, width, height):
        _, pose, left, right, face = zip(*self.buffer)
        raw = features.make_raw(np.stack(pose), np.stack(left), np.stack(right),
                                np.stack(face), width, height)
        seq = self.scale(features.clip_to_sequence(raw))[None].astype(np.float32)
        return self.model(seq, training=False).numpy()[0]

    def update(self, now, landmarks, width, height):
        self.buffer.append((now, *landmarks))
        while self.buffer and now - self.buffer[0][0] > config.WINDOW_SECONDS:
            self.buffer.popleft()

        self.frame_count += 1
        if self.frame_count % config.PREDICT_EVERY or len(self.buffer) < 10:
            return None

        probs = self.predict(width, height)
        best = int(probs.argmax())
        self.confidence = float(probs[best])
        self.seeing = self.labels[best] if self.confidence >= config.CONFIDENCE else "NOTHING"
        self.top = [(self.labels[i], float(probs[i])) for i in probs.argsort()[::-1][:3]]

        # accept a sign after N confident predictions in a row; a held sign only counts once
        self.recent.append(self.seeing)
        if self.seeing != self.blocked:
            self.blocked = None
        stable = len(self.recent) == self.recent.maxlen and len(set(self.recent)) == 1
        if (stable and self.seeing != "NOTHING" and self.seeing != self.blocked
                and now - self.last_accept >= config.COOLDOWN_SECONDS):
            self.last_accept, self.blocked = now, self.seeing
            return self.seeing
        return None
