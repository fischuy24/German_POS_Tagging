
from collections import Counter, defaultdict
from math import log

from data_loader import load_conllu, DATA_DIR, RESULTS_DIR
from baseline import format_accuracy


START = "<START>"
END = "<END>"
UNK = "<UNK>"


class HMMTagger:

    def __init__(self, alpha=0.1, rare_cutoff=1):

        self.alpha = alpha
        self.rare_cutoff = rare_cutoff

    # 1. Train the HMM model
    def fit(self, train_data):

        word_counts = Counter(
            word
            for sentence in train_data
            for word, tag in sentence
        )

        self.training_vocab = set(word_counts)

        # Replace rare words with UNK
        self.lexicon = {
            word
            for word, count in word_counts.items()
            if count > self.rare_cutoff
        }

        self.tag_counts = Counter(
            tag
            for sentence in train_data
            for word, tag in sentence
        )

        self.tags = sorted(self.tag_counts)

        self.emission_counts = defaultdict(Counter)
        transition_counts = defaultdict(Counter)

        # Count transitions and emissions
        for sentence in train_data:

            previous_tag = START

            for word, tag in sentence:

                observation = (
                    word if word in self.lexicon else UNK
                )

                self.emission_counts[tag][observation] += 1
                transition_counts[previous_tag][tag] += 1

                previous_tag = tag

            transition_counts[previous_tag][END] += 1

        # Calculate smoothed transition probabilities
        self.transition_log = {}

        for previous_tag in [START] + self.tags:

            possible_tags = (
                self.tags
                if previous_tag == START
                else self.tags + [END]
            )

            total = sum(
                transition_counts[previous_tag].values()
            )

            denominator = (
                total + self.alpha * len(possible_tags)
            )

            self.transition_log[previous_tag] = {

                tag: log(
                    (
                        transition_counts[previous_tag][tag]
                        + self.alpha
                    ) / denominator
                )

                for tag in possible_tags
            }

    # 2. Calculate emission probabilities
    def emission_log(self, word, tag):

        observation = (
            word if word in self.lexicon else UNK
        )

        numerator = (
            self.emission_counts[tag][observation]
            + self.alpha
        )

        denominator = (
            self.tag_counts[tag]
            + self.alpha * (len(self.lexicon) + 1)
        )

        return log(numerator / denominator)

    # 3. Viterbi decoding
    def predict(self, words):

        if not words:
            return []

        # Initialization
        scores = {

            tag: (
                self.transition_log[START][tag]
                + self.emission_log(words[0], tag)
            )

            for tag in self.tags
        }

        backpointers = []

        # Forward step
        for word in words[1:]:

            next_scores = {}
            pointers = {}

            for tag in self.tags:

                best_previous = max(
                    self.tags,
                    key=lambda prev: (
                        scores[prev]
                        + self.transition_log[prev][tag]
                    )
                )

                next_scores[tag] = (
                    scores[best_previous]
                    + self.transition_log[best_previous][tag]
                    + self.emission_log(word, tag)
                )

                pointers[tag] = best_previous

            scores = next_scores
            backpointers.append(pointers)

        # Find the best final tag
        best_last = max(
            self.tags,
            key=lambda tag: (
                scores[tag]
                + self.transition_log[tag][END]
            )
        )

        # Backtracking
        best_path = [best_last]

        for pointers in reversed(backpointers):
            best_path.append(pointers[best_path[-1]])

        return best_path[::-1]


# 4. Evaluate the HMM model
def evaluate_hmm(dataset, model):

    metrics = {
        "correct": 0,
        "total": 0,
        "known_correct": 0,
        "known_total": 0,
        "unknown_correct": 0,
        "unknown_total": 0
    }

    for sentence in dataset:

        words = [word for word, tag in sentence]

        predictions = model.predict(words)

        if len(predictions) != len(sentence):
            raise ValueError("Prediction length mismatch")

        for (word, gold_tag), predicted_tag in zip(
                sentence, predictions):

            metrics["total"] += 1

            group = (
                "known"
                if word in model.training_vocab
                else "unknown"
            )

            metrics[f"{group}_total"] += 1

            if predicted_tag == gold_tag:

                metrics["correct"] += 1
                metrics[f"{group}_correct"] += 1

    return metrics


# 5. Run the experiment
if __name__ == "__main__":

    print("Loading datasets...")

    train_data = load_conllu(
        DATA_DIR / "de_gsd-ud-train.conllu"
    )

    dev_data = load_conllu(
        DATA_DIR / "de_gsd-ud-dev.conllu"
    )

    print("Training HMM model...")

    model = HMMTagger(alpha=0.1, rare_cutoff=1)
    model.fit(train_data)

    print("Evaluating HMM on development set...")

    metrics = evaluate_hmm(dev_data, model)

    summary = [
        "",
        "Day 4: HMM POS Tagging",
        "Evaluation dataset: Development set",
        "Decoding algorithm: Viterbi",
        f"Smoothing alpha: {model.alpha}",
        f"Rare word cutoff: {model.rare_cutoff}",
        f"Training vocabulary: {len(model.training_vocab)}",
        f"Retained vocabulary: {len(model.lexicon)}",
        f"Number of POS tags: {len(model.tags)}",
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

    # Ambiguity experiment
    demo_sentences = [
        ["Er", "kauft", "das", "Buch", "."],
        ["Er", "kauft", "das", "."]
    ]

    summary.append("\nAmbiguity experiment:")

    for words in demo_sentences:

        tags = model.predict(words)
        summary.append(str(list(zip(words, tags))))

    # Print and save results
    for line in summary:
        print(line)

    RESULTS_DIR.mkdir(exist_ok=True)

    output_file = RESULTS_DIR / "day4_hmm_dev.txt"

    output_file.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )

    print("\nResults saved to:", output_file)
