import numpy as np

import config

L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 11, 12, 15, 16
POSE_POINTS = [11, 12, 13, 14, 15, 16]
POSE_NAMES = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]

FACE_NOSE, FACE_LIP, FACE_CHIN = 1, 13, 152
FACE_POINTS = [105, 334, 13, 152]
FACE_NAMES = ["brow_a", "brow_b", "upper_lip", "chin"]
FACE_BROWS = (105, 334)

# Left/right pose landmark pairs, swapped when a clip is mirrored.
POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]

PARTS = ("pose", "left", "right", "face")


def make_raw(pose, left, right, face, width, height):
    aspect = width / height
    pose = pose.astype(np.float32).copy()
    left, right, face = (a.astype(np.float32).copy() for a in (left, right, face))

    # drop pose points MediaPipe is unsure about
    if pose.shape[-1] == 4:
        pose[pose[..., 3] < 0.3, :3] = np.nan
        pose = pose[..., :3]
    # put x and y in the same units
    for a in (pose, left, right, face):
        a[..., 0] *= aspect
        a[..., 2] *= aspect
    return {"pose": pose, "left": left, "right": right, "face": face, "aspect": aspect}


def load_clip(path):
    d = np.load(path)
    return make_raw(d["pose"], d["left_hand"], d["right_hand"], d["face"],
                    int(d["width"]), int(d["height"]))


def fill_gaps(points):
    # fill missing frames with each landmark's nearest known position
    a = points.copy()
    seen = ~np.isnan(a).all(axis=2)
    detected = seen.any(axis=1)
    frames = np.arange(len(a))
    for n in range(a.shape[1]):
        ok = seen[:, n]
        if not ok.any():
            a[:, n] = 0.0
            continue
        idx = np.where(ok, frames, 0)
        np.maximum.accumulate(idx, out=idx)
        idx[:int(np.argmax(ok))] = int(np.argmax(ok))
        a[:, n] = a[idx, n]
    return a, detected


def _shoulder_width(pose):
    return np.nanmedian(np.linalg.norm(pose[:, L_SHOULDER, :2] - pose[:, R_SHOULDER, :2], axis=1))


def _wrist_travel(hand, unit):
    w = hand[:, 0, :2]
    ok = ~np.isnan(w).any(axis=1)
    if ok.sum() < 3:
        return 0.0
    return float(np.linalg.norm(np.diff(w[ok], axis=0), axis=1).sum() / unit)


def resting_hand(raw, ratio=config.RESTING_HAND_RATIO):
    unit = _shoulder_width(raw["pose"])
    if not np.isfinite(unit) or unit <= 0:
        return None
    travel = {side: _wrist_travel(raw[side], unit) for side in ("left", "right")}
    lo, hi = sorted(travel, key=travel.get)
    if travel[hi] > 0.5 and travel[lo] < ratio * travel[hi]:
        return lo
    return None


def vary_resting_hand(clip, rng):
    # hide or reshape the idle hand so the model can't rely on how it looks
    side = resting_hand(clip)
    if side is None:
        return clip
    hand = clip[side]
    if rng.random() < 0.35:
        hand[:] = np.nan
        return clip

    unit = _shoulder_width(clip["pose"])
    sizes = np.linalg.norm(hand[:, 9, :2] - hand[:, 0, :2], axis=1)
    if np.isnan(sizes).all():
        return clip
    size = np.nanmedian(sizes)
    if not np.isfinite(size) or size <= 0:
        return clip

    wrist = hand[:, :1, :2]
    theta = np.radians(rng.uniform(-40, 40))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    shape = (hand[..., :2] - wrist) @ rot.T * rng.uniform(0.7, 1.2)
    shape += rng.normal(0, 0.25 * size, size=(1, 21, 2)).astype(np.float32)
    shape += rng.normal(0, 0.03 * size, size=shape.shape).astype(np.float32)
    shift = rng.normal(0, 0.15 * unit, size=(1, 1, 2)).astype(np.float32)

    hand[..., :2] = wrist + shift + shape
    w = L_WRIST if side == "left" else R_WRIST
    clip["pose"][:, w, :2] += shift[0]
    return clip


def augment(raw, rng, mirror_prob=0.5, max_rotation_deg=8, max_stretch=0.15):
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    aspect = out["aspect"]

    # mirror = left-handed signer
    if rng.random() < mirror_prob:
        for k in PARTS:
            out[k][..., 0] = aspect - out[k][..., 0]
        out["left"], out["right"] = out["right"], out["left"]
        for a, b in POSE_PAIRS:
            out["pose"][:, [a, b]] = out["pose"][:, [b, a]]
        a, b = FACE_BROWS
        out["face"][:, [a, b]] = out["face"][:, [b, a]]

    # camera tilt
    theta = np.radians(rng.uniform(-max_rotation_deg, max_rotation_deg))
    c, s = np.cos(theta), np.sin(theta)
    cx, cy = aspect / 2, 0.5
    for k in PARTS:
        x, y = out[k][..., 0] - cx, out[k][..., 1] - cy
        out[k][..., 0] = cx + c * x - s * y
        out[k][..., 1] = cy + s * x + c * y

    # camera height / posture
    stretch = rng.uniform(1 - max_stretch, 1 + max_stretch)
    shoulder_y = np.nanmean(out["pose"][:, [L_SHOULDER, R_SHOULDER], 1])
    if np.isfinite(shoulder_y):
        for k in PARTS:
            out[k][..., 1] = shoulder_y + (out[k][..., 1] - shoulder_y) * stretch

    if rng.random() < config.RESTING_HAND_PROB:
        vary_resting_hand(out, rng)
    return out


def frame_features(raw):
    pose, _ = fill_gaps(raw["pose"])
    face, _ = fill_gaps(raw["face"])
    left, left_seen = fill_gaps(raw["left"])
    right, right_seen = fill_gaps(raw["right"])

    # everything is measured from the shoulder midpoint, in shoulder widths
    ls, rs = pose[:, L_SHOULDER, :2], pose[:, R_SHOULDER, :2]
    origin = (ls + rs) / 2
    unit = np.maximum(np.linalg.norm(ls - rs, axis=1), 1e-3)

    def on_body(points):
        r = (points[..., :2] - origin[:, None]) / unit[:, None, None]
        return r.reshape(len(r), -1)

    # facial expression relative to the nose, not the face's position on the body
    nose = face[:, FACE_NOSE, :2]
    face_size = np.maximum(np.linalg.norm(face[:, FACE_CHIN, :2] - nose, axis=1), 1e-3)
    expression = (face[:, FACE_POINTS, :2] - nose[:, None]) / face_size[:, None, None]
    mouth = face[:, FACE_LIP, :2]

    shoulder_z = (pose[:, L_SHOULDER, 2] + pose[:, R_SHOULDER, 2]) / 2
    reach = np.stack([(shoulder_z - pose[:, w, 2]) / unit for w in (L_WRIST, R_WRIST)], axis=1)

    def hand_features(hand):
        size = np.maximum(np.linalg.norm(hand[:, 9, :2] - hand[:, 0, :2], axis=1), 1e-3)
        shape = (hand - hand[:, :1])[..., :2] / size[:, None, None]
        parts = [
            shape.reshape(len(hand), -1),
            on_body(hand[:, [0, 8]]),
            (np.linalg.norm(hand[:, 8, :2] - mouth, axis=1) / unit)[:, None],
        ]
        if config.USE_HAND_SIZE:
            parts.append((size / unit)[:, None])
        if config.USE_POINTING:  # fingertip closer to the camera than the knuckle
            parts.append(((hand[:, 5, 2] - hand[:, 8, 2]) / size)[:, None])
        return np.concatenate(parts, axis=1)

    feats = np.concatenate([
        on_body(pose[:, POSE_POINTS]),
        expression.reshape(len(expression), -1),
        *([reach] if config.USE_ARM_REACH else []),
        hand_features(left),
        hand_features(right),
        left_seen[:, None].astype(np.float32),
        right_seen[:, None].astype(np.float32),
    ], axis=1)
    return np.nan_to_num(feats).astype(np.float32)


def feature_names():
    names = [f"body {p} {ax}" for p in POSE_NAMES for ax in "xy"]
    names += [f"face {p} (from nose) {ax}" for p in FACE_NAMES for ax in "xy"]
    if config.USE_ARM_REACH:
        names += ["left arm reach", "right arm reach"]
    for hand in ("left", "right"):
        names += [f"{hand} hand shape pt{i} {ax}" for i in range(21) for ax in "xy"]
        names += [f"{hand} {p} position {ax}" for p in ("wrist", "index tip") for ax in "xy"]
        names += [f"{hand} index tip to mouth"]
        if config.USE_HAND_SIZE:
            names += [f"{hand} hand size vs shoulders"]
        if config.USE_POINTING:
            names += [f"{hand} index pointing toward camera"]
    names += ["left hand detected", "right hand detected"]
    return names


def resample(feats, n=config.SEQ_LEN):
    t = len(feats)
    if t == 1:
        return np.repeat(feats, n, axis=0)
    pos = np.linspace(0, t - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    frac = (pos - lo)[:, None]
    return feats[lo] * (1 - frac) + feats[hi] * frac


def clip_to_sequence(raw, rng=None, max_trim=0.1, seq_len=config.SEQ_LEN):
    feats = frame_features(raw)
    # random trim at each end simulates faster/slower signing
    if rng is not None and len(feats) > 10:
        t = len(feats)
        start = rng.integers(0, int(t * max_trim) + 1)
        end = t - rng.integers(0, int(t * max_trim) + 1)
        feats = feats[start:max(end, start + 2)]
    return resample(feats, seq_len)
