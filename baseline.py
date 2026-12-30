
from collections import Counter, defaultdict
from data_loader import load_conllu, DATA_DIR, RESULTS_DIR


# 1. Train the baseline model
def train_baseline(train_data):

    word_tag_counts = defaultdict(Counter)
    tag_counts = Counter()

    for sentence in train_data:
        for word, tag in sentence:

            word_tag_counts[word][tag] += 1
            tag_counts[tag] += 1

    # Select the most frequent tag for each word
    word_to_tag = {}

    for word, counts in word_tag_counts.items():
        word_to_tag[word] = counts.most_common(1)[0][0]

    # Default tag for unknown words
    default_tag = tag_counts.most_common(1)[0][0]

    return word_to_tag, default_tag, word_tag_counts


# 2. Predict POS tags
def predict_sentence(words, word_to_tag, default_tag):

    predictions = []

    for word in words:
        tag = word_to_tag.get(word, default_tag)
        predictions.append(tag)

    return predictions


# 3. Evaluate the baseline model
def evaluate_baseline(dataset, word_to_tag, default_tag):

    correct = 0
    total = 0

    known_correct = 0
    known_total = 0

    unknown_correct = 0
    unknown_total = 0

    for sentence in dataset:

        words = [word for word, tag in sentence]

        predictions = predict_sentence(
            words, word_to_tag, default_tag
        )

        for (word, gold_tag), predicted_tag in zip(
                sentence, predictions):

            total += 1

            if predicted_tag == gold_tag:
                correct += 1

            # Known words
            if word in word_to_tag:

                known_total += 1

                if predicted_tag == gold_tag:
                    known_correct += 1

            # Unknown words
            else:

                unknown_total += 1

                if predicted_tag == gold_tag:
                    unknown_correct += 1

    return {
        "correct": correct,
        "total": total,
        "known_correct": known_correct,
        "known_total": known_total,
        "unknown_correct": unknown_correct,
        "unknown_total": unknown_total
    }


# 4. Format accuracy results
def format_accuracy(name, correct, total):

    if total == 0:
        return f"{name}: N/A (0 tokens)"

    accuracy = correct / total * 100

    return f"{name}: {accuracy:.2f}% ({correct}/{total})"


# 5. Run the experiment
if __name__ == "__main__":

    train_data = load_conllu(
        DATA_DIR / "de_gsd-ud-train.conllu"
    )

    dev_data = load_conllu(
        DATA_DIR / "de_gsd-ud-dev.conllu"
    )

    # Train the model
    word_to_tag, default_tag, word_tag_counts = \
        train_baseline(train_data)

    # Evaluate on the development set
    metrics = evaluate_baseline(
        dev_data, word_to_tag, default_tag
    )

    summary = [
        "Day 3: Most Frequent Tag Baseline",
        "Evaluation dataset: Development set",
        f"Vocabulary size: {len(word_to_tag)}",
        f"Default tag: {default_tag}",
        f"Tag counts for 'das': "
        f"{dict(word_tag_counts.get('das', {}))}",
        "",
        format_accuracy(
            "Overall accuracy",
            metrics["correct"],
            metrics["total"]
        ),
        format_accuracy(
            "Known word accuracy",
            metrics["known_correct"],
            metrics["known_total"]
        ),
        format_accuracy(
            "Unknown word accuracy",
            metrics["unknown_correct"],
            metrics["unknown_total"]
        )
    ]

    # Test lexical ambiguity
    demo_sentences = [
        ["Er", "kauft", "das", "Buch", "."],
        ["Er", "kauft", "das", "."]
    ]

    summary.append("\nAmbiguity experiment:")

    for words in demo_sentences:

        tags = predict_sentence(
            words, word_to_tag, default_tag
        )

        summary.append(str(list(zip(words, tags))))

    summary.append("\nDiagnostic for 'kauft':")

    summary.append(
        f"In training vocabulary: {'kauft' in word_to_tag}"
    )

    summary.append(
        f"Tag counts: {dict(word_tag_counts.get('kauft', {}))}"
    )

    # Print results
    for line in summary:
        print(line)

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)

    output_file = RESULTS_DIR / "day3_baseline_dev.txt"

    output_file.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )

    print("\nResults saved to:", output_file)
