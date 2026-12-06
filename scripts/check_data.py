"""Clip counts and hand-tracking rates per sign and session.

    python -m scripts.check_data
"""

import pandas as pd

import config
from bslr.dataset import hand_tracking_rate, list_clips


def main():
    rows = [{"session": s, "label": l, "tracked": hand_tracking_rate(p), "clip": p.name}
            for p, l, s in list_clips(config.sessions())]
    if not rows:
        raise SystemExit(f"No recordings found in {config.DATA_DIR}. Record some with scripts.record.")
    df = pd.DataFrame(rows)
    table = df.groupby(["label", "session"])["tracked"].agg(clips="count", tracked="mean")
    print(table.unstack("session").reindex(config.LABELS).round(2).to_string())

    weak = df[(df.label != "NOTHING") & (df.tracked < 0.5)]
    print(f"\n{len(weak)} sign clips with hands tracked in under half their frames")
    if len(weak):
        print(weak.to_string(index=False))


if __name__ == "__main__":
    main()
