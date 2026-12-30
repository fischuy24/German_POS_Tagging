
import spacy

# Load the German model
nlp = spacy.load("de_core_news_sm")

# Test sentences
sentences = [
    "Die Katze schläft.",
    "Er kauft das Buch.",
    "Er kauft das.",
    "Die Fliegen fliegen.",
    "Ich weiß, dass er arbeitet."
]

# Process each sentence
for sentence in sentences:
    print("\nSentence:", sentence)

    doc = nlp(sentence)

    for token in doc:
        print(token.text, token.pos_)
