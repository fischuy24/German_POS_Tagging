
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


# Read a CoNLL-U file
def load_conllu(file_path):

    sentences = []
    sentence = []

    with open(file_path, "r", encoding="utf-8") as file:

        for raw_line in file:

            line = raw_line.rstrip("\r\n")

            # Sentence boundary
            if not line.strip():
                if sentence:
                    sentences.append(sentence)
                    sentence = []
                continue

            # Skip comments
            if line.startswith("#"):
                continue

            # Split the line into columns
            columns = line.split("\t")

            if len(columns) != 10:
                raise ValueError(f"Invalid CoNLL-U line: {line}")

            # Skip multiword token ranges and empty nodes
            if not columns[0].isdigit():
                continue

            # Extract word and POS tag
            word = columns[1]
            pos = columns[3]

            sentence.append((word, pos))

    # Save the last sentence if necessary
    if sentence:
        sentences.append(sentence)

    if not sentences:
        raise ValueError(f"No sentences found in {file_path}")

    return sentences


# Run the data loading experiment
if __name__ == "__main__":

    summary = []

    for split in ["train", "dev", "test"]:

        file_path = DATA_DIR / f"de_gsd-ud-{split}.conllu"

        dataset = load_conllu(file_path)

        token_count = sum(len(sentence) for sentence in dataset)

        summary.append(
            f"{split}: {len(dataset)} sentences, "
            f"{token_count} tokens"
        )

        if split == "train":
            print("First training sentence:")
            print(dataset[0])

    # Print dataset statistics
    print("\nDataset summary:")

    for line in summary:
        print(line)

    # Save experiment results
    RESULTS_DIR.mkdir(exist_ok=True)

    output_file = RESULTS_DIR / "day2_dataset_summary.txt"

    output_file.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )

    print("\nResults saved to:", output_file)
