# German Part-of-Speech Tagging

**A comparative study of most frequent tag and hidden Markov models**

This learning project investigates whether contextual information improves German part-of-speech (POS) tagging, particularly for ambiguous and unseen words. It connects linguistic analysis with statistical sequence modelling.

## Dataset

Universal Dependencies (UD) German-GSD, using the Universal POS (UPOS) tag set of 17 categories. See [data/README.md](data/README.md) for source, licensing, release and dataset setup.

| Split | Sentences | Tokens |
| --- | ---: | ---: |
| Training | 13,813 | 263,777 |
| Development | 799 | 12,480 |
| Test | 977 | 16,499 |

## Methods

- **Most Frequent Tag (MFT) baseline:** assigns the most frequent training-set tag to each case-sensitive word form. For unseen words, it predicts the most common training tag, NOUN.
- **Hidden Markov Model (HMM):** a first-order sequence model using transition and emission probabilities with additive smoothing (alpha = 0.1). Words occurring once in training are mapped to an unknown-word symbol, as are unseen words. Viterbi decoding finds the highest-scoring tag sequence.
- **spaCy demonstration:** a preliminary experiment illustrating German POS tagging with a pretrained model. This is not part of the controlled comparison between the two statistical models.

Both statistical models are trained on the training split and evaluated against token-level gold UPOS labels. The development split is used for preliminary evaluation; the test split is reserved for the final comparison. Gold token boundaries are used for both models.

## Results

### Development set

| Metric | MFT | HMM |
| --- | ---: | ---: |
| Overall accuracy | 89.26% | 88.81% |
| Known words | 94.24% | 92.85% |
| Unknown words | 46.83% | 54.46% |

### Test set

| Metric | MFT | HMM | HMM minus MFT |
| --- | ---: | ---: | ---: |
| Overall | 88.69% | 88.42% | -0.27 pp |
| Known words | 94.39% | 92.71% | -1.68 pp |
| Unknown words | 45.70% | 56.06% | +10.35 pp |
| Known singleton words | 92.05% | 52.27% | -39.77 pp |
| Known frequent words | 94.53% | 95.03% | +0.51 pp |

Differences are computed from unrounded proportions. Known and unknown refer to membership in the full training vocabulary; singleton words occur once in training, and frequent words occur at least twice.

The HMM improved accuracy on unseen words and resolved some contextual ambiguities, but its overall accuracy was slightly lower. The largest loss occurred for words seen only once in training. In the test-set error analysis, PRON-to-DET confusions decreased, whereas NOUN-to-PROPN confusions increased. The findings illustrate a trade-off between lexical memorisation and contextual generalisation rather than an overall superiority of either model.

## Reproducing the experiments

The project was run with Python 3.9.6 on macOS. Place the three CoNLL-U files in `data/` as described above. From the project root, run:

```bash
python data_loader.py
python baseline.py
python hmm_tagger.py
python evaluate.py
python analyze_errors.py
```

The statistical scripts use the Python standard library. Evaluation outputs and aggregate error summaries are saved under `results/`. The full token-level error files are generated locally and are not redistributed in this repository.

For the optional Day 1 spaCy demonstration, use a compatible Python 3.9 environment:

```bash
python -m pip install -r requirements.txt
python -m spacy download de_core_news_sm-3.7.0 --direct
python pos_tagging.py
```

## Project files

| File | Purpose |
| --- | --- |
| `pos_tagging.py` | Pretrained spaCy demonstration |
| `data_loader.py` | Reads CoNLL-U and summarises the corpus |
| `baseline.py` | Trains and evaluates the MFT baseline |
| `hmm_tagger.py` | HMM training and Viterbi decoding |
| `evaluate.py` | Final test-set comparison and error extraction |
| `analyze_errors.py` | Reproduces selected aggregate error-analysis counts |
| `report.md` | Experimental report, interpretation and limitations |
| `results/` | Experiment summaries and metrics |

## Limitations and future work

The experiment uses one treebank and one fixed HMM configuration. It does not measure statistical significance or isolate the separate effects of smoothing, singleton handling and transition probabilities. A useful next step would be to investigate alternative unknown-word representations using German morphological features such as suffixes and capitalisation, selecting configurations on the development set before evaluation on a separate test set.

## Learning context

This project was developed as a practical exercise in preparation for graduate study in computational linguistics. AI-assisted guidance was used for implementation and documentation. The local environment was configured and the experiments were run by the project author. The purpose is to understand and interpret statistical NLP methods, rather than to claim a novel model.
