"""Leave-one-session-out cross-validation.

    python -m scripts.cross_validate                  # all sessions in config
    python -m scripts.cross_validate --sessions s1 s2 s3 s4 s5 s6 s7

Each session is held out in turn; a fresh model is trained on the rest.
Writes logs/cross_validation.csv and a combined confusion matrix.
"""

import argparse
import time

import numpy as np
import pandas as pd
import tensorflow as tf

import config
from bslr import dataset, model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sessions", nargs="+", default=None)
    args = parser.parse_args()

    args.sessions = args.sessions or config.sessions()
    if len(args.sessions) < 2:
        raise SystemExit("Cross-validation needs at least two recorded sessions.")
    clips = dataset.list_clips(args.sessions)
    total = np.zeros((len(config.LABELS),) * 2, dtype=int)
    rows = []

    for held_out in args.sessions:
        start = time.time()
        rng = np.random.default_rng(config.SEED)
        tf.random.set_seed(config.SEED)

        fit, val = dataset.split_validation([c for c in clips if c[2] != held_out], rng)
        X_train, y_train, _ = dataset.build(fit, config.AUGMENT_COPIES, rng)
        X_val, y_val, _ = dataset.build(val)
        X_test, y_test, _ = dataset.build([c for c in clips if c[2] == held_out])

        net, scale, _ = model.train(X_train, y_train, X_val, y_val, verbose=0)
        pred = net.predict(scale(X_test), verbose=0).argmax(axis=1)
        total += report.confusion(y_test, pred)

        row = {"session": held_out, "clips": len(y_test), "accuracy": np.mean(pred == y_test)}
        row.update({lab: np.mean(pred[y_test == i] == i) for i, lab in enumerate(config.LABELS)})
        rows.append(row)
        print(f"{held_out}: {row['accuracy']:.1%} on {len(y_test)} clips ({time.time() - start:.0f}s)")

    results = pd.DataFrame(rows).set_index("session")
    print("\n" + (results.drop(columns="clips") * 100).round(1).to_string())
    acc = results["accuracy"]
    print(f"\nMean {acc.mean():.1%} (SD {acc.std():.1%}, range {acc.min():.1%}-{acc.max():.1%}); "
          f"pooled {np.trace(total) / total.sum():.1%} over {total.sum()} clips")

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.LOG_DIR / "cross_validation.csv")
    report.save_confusion(total, config.LOG_DIR / "confusion_cross_validation.png",
                          "Leave-one-session-out: all sessions combined")


if __name__ == "__main__":
    main()
