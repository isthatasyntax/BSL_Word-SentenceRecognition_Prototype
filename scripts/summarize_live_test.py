"""Summarise a live test log.

    python -m scripts.summarize_live_test logs/live_test/20261129_143114_signer1_attempts.csv
"""

import argparse

import pandas as pd


def print_summary(t):
    print(f"Signer: {t.signer.iloc[0]}   Conditions: {t.conditions.iloc[0]}   Attempts: {len(t)}\n")
    per = t.groupby("target_english").agg(attempts=("correct", "size"), correct=("correct", "sum"),
                                          missed=("deletions", "sum"), wrong=("substitutions", "sum"),
                                          extra=("insertions", "sum"))
    per["accuracy %"] = (100 * per.correct / per.attempts).round(1)
    print(per.to_string(), "\n")

    n_signs = t.target.str.split().str.len().sum()
    errors = t[["substitutions", "insertions", "deletions"]].to_numpy().sum()
    print(f"Sentences correct:  {t.correct.mean():.1%} ({t.correct.sum()}/{len(t)})")
    print(f"Right English shown: {t.phrase_correct.mean():.1%}")
    print(f"Sign error rate:    {errors / n_signs:.1%} ({errors} errors over {n_signs} signs)")
    print(f"Time per attempt:   {t.duration_s.mean():.1f}s")

    wrong = t.loc[~t.correct, ["attempt", "target", "recognised", "alignment"]]
    if len(wrong):
        print("\nWrong attempts:\n" + wrong.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", help="an *_attempts.csv (or older *_trials.csv) file")
    print_summary(pd.read_csv(parser.parse_args().log))


if __name__ == "__main__":
    main()
