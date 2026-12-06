"""Train a model on your recorded sessions.

    python -m scripts.train                     # train on every session in data/
    python -m scripts.train --test s3           # hold s3 back and score the model on it
    python -m scripts.train --train s1 s2 --test s3
"""

import argparse

import numpy as np
import tensorflow as tf

import config
from bslr import dataset, model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", nargs="+", help="sessions to train on (default: all others)")
    parser.add_argument("--test", nargs="+", default=[], help="sessions to keep back for testing")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    found = config.sessions()
    if not found:
        raise SystemExit(f"No recordings found in {config.DATA_DIR}. Record some with scripts.record.")
    train_sessions = args.train or [s for s in found if s not in args.test]
    if set(train_sessions) & set(args.test):
        raise SystemExit("A session cannot be used for both training and testing.")
    if not train_sessions:
        raise SystemExit("Nothing left to train on.")

    rng = np.random.default_rng(config.SEED)
    tf.random.set_seed(config.SEED)

    fit_clips, val_clips = dataset.split_validation(dataset.list_clips(train_sessions), rng)
    X_train, y_train, _ = dataset.build(fit_clips, config.AUGMENT_COPIES, rng)
    X_val, y_val, _ = dataset.build(val_clips)
    print(f"Training on {', '.join(train_sessions)}: {len(fit_clips)} clips "
          f"({len(X_train)} with augmentation), {len(val_clips)} held back for validation")

    net, scale, history = model.train(X_train, y_train, X_val, y_val)
    val_acc = np.mean(net.predict(scale(X_val), verbose=0).argmax(axis=1) == y_val)
    print(f"\nValidation accuracy: {val_acc:.1%} (clips from the training sessions)")
    report.save_history(history, config.LOG_DIR / "training_curve.png")

    if args.test:
        # the honest score: sessions the model never saw
        X_test, y_test, test_paths = dataset.build(dataset.list_clips(args.test))
        probs = net.predict(scale(X_test), verbose=0)
        pred = probs.argmax(axis=1)
        print(f"\nTest on unseen session(s) {', '.join(args.test)}")
        report.summarise(y_test, pred)
        for path, true, guess, p in zip(test_paths, y_test, pred, probs):
            if true != guess:
                print(f"  {path.relative_to(config.DATA_DIR)}: {config.LABELS[true]} -> "
                      f"{config.LABELS[guess]} ({p[guess]:.2f})")
        report.save_confusion(report.confusion(y_test, pred),
                              config.LOG_DIR / f"confusion_{'_'.join(args.test)}.png",
                              f"Test on {', '.join(args.test)}")

    if not args.no_save:
        model.save(net, scale)
        print(f"\nSaved your model to {config.MODEL_DIR}. The live demo and test now use it.")


if __name__ == "__main__":
    main()
