
import csv
from collections import Counter

from data_loader import load_conllu, DATA_DIR, RESULTS_DIR
from baseline import (
    train_baseline,
    predict_sentence,
    format_accuracy
)
from hmm_tagger import HMMTagger


MODELS = ["Baseline", "HMM"]

GROUPS = [
    "Overall",
    "Known",
    "Unknown",
    "Known singleton",
    "Known frequent"
]


# 1. Compare the two models
def compare_models(dataset, word_to_tag,
                   default_tag, word_tag_counts, hmm):

    metrics = {
        model: {
            group: Counter()
            for group in GROUPS
        }
        for model in MODELS
    }

    confusions = Counter()
    outcomes = Counter()
    errors = []

    for sentence_id, sentence in enumerate(dataset, 1):

        words = [word for word, tag in sentence]

        baseline_tags = predict_sentence(
            words, word_to_tag, default_tag
        )

        hmm_tags = hmm.predict(words)

        if len(baseline_tags) != len(sentence):
            raise ValueError("Baseline length mismatch")

        if len(hmm_tags) != len(sentence):
            raise ValueError("HMM length mismatch")

        for token_id, item in enumerate(sentence, 1):

            word, gold_tag = item

            baseline_tag = baseline_tags[token_id - 1]
            hmm_tag = hmm_tags[token_id - 1]

            train_frequency = sum(
                word_tag_counts.get(word, {}).values()
            )

            status = (
                "Known"
                if word in word_to_tag
                else "Unknown"
            )

            groups = ["Overall", status]

            if status == "Known":
                if train_frequency == 1:
                    groups.append("Known singleton")
                else:
                    groups.append("Known frequent")

            predictions = {
                "Baseline": baseline_tag,
                "HMM": hmm_tag
            }

            # Accuracy and confusion statistics
            for model, predicted_tag in predictions.items():

                for group in groups:

                    metrics[model][group]["total"] += 1

                    if predicted_tag == gold_tag:
                        metrics[model][group]["correct"] += 1

                if predicted_tag != gold_tag:

                    confusions[
                        (model, gold_tag, predicted_tag)
                    ] += 1

            baseline_correct = baseline_tag == gold_tag
            hmm_correct = hmm_tag == gold_tag

            # Classify the comparison outcome
            if baseline_correct and hmm_correct:
                outcome = "Both correct"

            elif not baseline_correct and hmm_correct:
                outcome = "HMM fixed"

            elif baseline_correct and not hmm_correct:
                outcome = "HMM regressed"

            else:
                outcome = "Both wrong"

            outcomes[outcome] += 1

            # Store incorrect predictions
            if outcome != "Both correct":

                errors.append({
                    "sentence_id": sentence_id,
                    "token_id": token_id,
                    "tokenized_sentence": " ".join(words),
                    "word": word,
                    "gold_tag": gold_tag,
                    "baseline_tag": baseline_tag,
                    "hmm_tag": hmm_tag,
                    "status": status,
                    "train_frequency": train_frequency,
                    "outcome": outcome
                })

    return metrics, confusions, outcomes, errors


# 2. Calculate accuracy
def accuracy(correct, total):

    if total == 0:
        return None

    return correct / total * 100


# 3. Save CSV files
def save_csv(filename, rows, fieldnames):

    path = RESULTS_DIR / filename

    with path.open(
            "w", encoding="utf-8-sig", newline="") as file:

        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# 4. Select representative candidate cases
def select_error_cases(errors):

    selected = []
    seen = set()

    def add_cases(condition, reason, limit):

        count = 0

        for row in errors:

            key = (row["sentence_id"], row["token_id"])

            if key in seen or not condition(row):
                continue

            selected.append({
                "sample_reason": reason,
                **row
            })

            seen.add(key)
            count += 1

            if count >= limit:
                break

    for outcome in [
        "HMM fixed",
        "HMM regressed",
        "Both wrong"
    ]:

        for status in ["Known", "Unknown"]:

            add_cases(
                lambda row: (
                    row["outcome"] == outcome
                    and row["status"] == status
                ),
                f"{outcome}: {status}",
                2
            )

    # Target specific POS confusions
    target_pairs = [
        ("DET", "PRON"),
        ("AUX", "VERB"),
        ("NOUN", "PROPN"),
        ("ADJ", "ADV")
    ]

    for first, second in target_pairs:

        def matches(row):

            gold = row["gold_tag"]

            return (
                {gold, row["baseline_tag"]} == {first, second}
                or
                {gold, row["hmm_tag"]} == {first, second}
            )

        add_cases(
            matches,
            f"{first}/{second} confusion",
            1
        )

    return selected


# 5. Run final test evaluation
if __name__ == "__main__":

    print("Loading training and test datasets...")

    train_data = load_conllu(
        DATA_DIR / "de_gsd-ud-train.conllu"
    )

    test_data = load_conllu(
        DATA_DIR / "de_gsd-ud-test.conllu"
    )

    print("Training baseline model...")

    word_to_tag, default_tag, word_tag_counts = \
        train_baseline(train_data)

    print("Training HMM model...")

    hmm = HMMTagger(alpha=0.1, rare_cutoff=1)
    hmm.fit(train_data)

    if set(word_to_tag) != hmm.training_vocab:
        raise ValueError("Training vocabulary mismatch")

    print("Evaluating both models on test set...")

    metrics, confusions, outcomes, errors = compare_models(
        test_data,
        word_to_tag,
        default_tag,
        word_tag_counts,
        hmm
    )

    RESULTS_DIR.mkdir(exist_ok=True)

    summary = [
        "Day 5: Final Test Set Evaluation",
        f"Test sentences: {len(test_data)}",
        "",
        "Model accuracy comparison:"
    ]

    metric_rows = []

    # Summarize model performance
    for group in GROUPS:

        summary.append(f"\n{group}:")

        scores = {}

        for model in MODELS:

            correct = metrics[model][group]["correct"]
            total = metrics[model][group]["total"]

            score = accuracy(correct, total)
            scores[model] = score

            summary.append(
                format_accuracy(model, correct, total)
            )

            metric_rows.append({
                "group": group,
                "model": model,
                "correct": correct,
                "total": total,
                "accuracy_percent": (
                    f"{score:.2f}"
                    if score is not None
                    else ""
                )
            })

        if all(score is not None for score in scores.values()):

            difference = scores["HMM"] - scores["Baseline"]

            summary.append(
                f"HMM - Baseline: {difference:+.2f} pp"
            )

    # Prediction outcome statistics
    summary.append("\nPrediction outcomes:")

    for outcome, count in outcomes.most_common():
        summary.append(f"{outcome}: {count}")

    # Most frequent POS confusions
    summary.append("\nTop POS confusions:")

    for model in MODELS:

        summary.append(f"\n{model}:")

        model_confusions = [
            (gold, predicted, count)
            for (name, gold, predicted), count
            in confusions.most_common()
            if name == model
        ]

        for gold, predicted, count in model_confusions[:5]:

            summary.append(
                f"{gold} -> {predicted}: {count}"
            )

    # Save accuracy results
    save_csv(
        "test_metrics.csv",
        metric_rows,
        [
            "group", "model", "correct",
            "total", "accuracy_percent"
        ]
    )

    # Save POS confusion statistics
    confusion_rows = [
        {
            "model": model,
            "gold_tag": gold,
            "predicted_tag": predicted,
            "count": count
        }
        for (model, gold, predicted), count
        in confusions.most_common()
    ]

    save_csv(
        "test_confusions.csv",
        confusion_rows,
        [
            "model", "gold_tag",
            "predicted_tag", "count"
        ]
    )

    # Save all errors
    error_fields = [
        "sentence_id", "token_id", "tokenized_sentence",
        "word", "gold_tag", "baseline_tag", "hmm_tag",
        "status", "train_frequency", "outcome"
    ]

    save_csv(
        "test_errors.csv",
        errors,
        error_fields
    )

    # Save selected candidate cases
    selected = select_error_cases(errors)

    save_csv(
        "sample_error_cases.csv",
        selected,
        ["sample_reason"] + error_fields
    )

    summary.append(
        f"\nSelected candidate cases: {len(selected)}"
    )

    # Save the final summary
    output_file = RESULTS_DIR / "test_comparison.txt"

    output_file.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )

    for line in summary:
        print(line)

    print("\nAll results saved to:", RESULTS_DIR)
