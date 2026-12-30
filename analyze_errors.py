"""Summarise selected error patterns from the existing Day 5 CSV.

No training, prediction, or changes to the original results are performed.
"""
import csv
from collections import Counter
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    input_path = RESULTS_DIR / "test_errors.csv"
    if not input_path.exists():
        raise SystemExit("Missing results/test_errors.csv. Run evaluate.py first.")

    with input_path.open(encoding="utf-8-sig", newline="") as f:
        errors = list(csv.DictReader(f))

    baseline_confusions = Counter(
        (r["gold_tag"], r["baseline_tag"])
        for r in errors if r["gold_tag"] != r["baseline_tag"]
    )
    hmm_confusions = Counter(
        (r["gold_tag"], r["hmm_tag"])
        for r in errors if r["gold_tag"] != r["hmm_tag"]
    )

    # The baseline always predicts DET for lowercase das, so every gold
    # PRON occurrence of das is included in the at-least-one-error CSV.
    das_pron = [
        r for r in errors if r["word"] == "das" and r["gold_tag"] == "PRON"
    ]
    mismatches = [
        r for r in errors if r["gold_tag"] == "NOUN" and r["hmm_tag"] == "PROPN"
    ]
    freq_groups = Counter(
        "Unknown" if int(r["train_frequency"]) == 0 else
        "Known singleton" if int(r["train_frequency"]) == 1 else
        "Known frequent"
        for r in mismatches
    )
    outcomes = Counter(r["outcome"] for r in errors)
    lines = [
        "Day 6: Selected aggregate linguistic error patterns",
        "Source: Day 5 test_errors.csv (at least one model incorrect)",
        f"Rows: {len(errors)}",
        f"HMM fixed: {outcomes['HMM fixed']}",
        f"HMM regressed: {outcomes['HMM regressed']}",
        "",
        "PRON -> DET",
        f"Baseline: {baseline_confusions[('PRON', 'DET')]}",
        f"HMM: {hmm_confusions[('PRON', 'DET')]}",
        "",
        "Lowercase das with gold PRON (baseline always predicts DET)",
        f"Occurrences: {len(das_pron)}",
        f"Baseline correct: {sum(r['baseline_tag'] == 'PRON' for r in das_pron)}",
        f"HMM correct: {sum(r['hmm_tag'] == 'PRON' for r in das_pron)}",
        "",
        "NOUN -> PROPN",
        f"Baseline: {baseline_confusions[('NOUN', 'PROPN')]}",
        f"HMM: {hmm_confusions[('NOUN', 'PROPN')]}",
        f"HMM unknown: {freq_groups['Unknown']}",
        f"HMM known singleton: {freq_groups['Known singleton']}",
        f"HMM known frequent: {freq_groups['Known frequent']}",
    ]
    summary = "\n".join(lines) + "\n"
    output_path = RESULTS_DIR / "linguistic_summary.txt"
    output_path.write_text(summary, encoding="utf-8")
    print(summary)
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
