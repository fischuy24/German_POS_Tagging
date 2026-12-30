# German Part-of-Speech Tagging: A Comparative Study of Most Frequent Tag and Hidden Markov Models

## Abstract

This project compares a lexical most frequent tag (MFT) baseline and a first-order hidden Markov model (HMM) for German part-of-speech (POS) tagging on Universal Dependencies German-GSD. Both models use the same training data and gold-tokenised evaluation data. On the test set, the baseline achieved 88.69% overall accuracy and the HMM achieved 88.42%. However, the HMM performed better on unknown words (56.06% versus 45.70%) and reduced selected ambiguity-related errors. Analysis by training-word frequency revealed that mapping singleton words to an unknown-word symbol was associated with considerably lower accuracy on these words. The experiment illustrates the trade-off between lexical knowledge and contextual generalisation and motivates further investigation of German morphology in unknown-word handling.

## 1. Research question

POS tagging assigns grammatical categories to words in context. A word form can have multiple grammatical functions: for example, the German form *das* can function as a determiner or a pronoun. Consequently, a system that considers only individual word forms may fail to distinguish their contextual uses.

This study asks whether a simple contextual sequence model can improve tagging compared with a lexical frequency baseline, particularly for ambiguous and previously unseen words. It also examines cases in which the contextual model does not improve performance. The objective is to understand model behaviour, not to achieve state-of-the-art accuracy.

## 2. Dataset and experimental design

The data come from UD German-GSD, using the 17-category Universal POS tag set. The CoNLL-U files were parsed at word level; multiword-token range rows and empty nodes were excluded, and punctuation was included. Both models received identical sequences of gold token forms. The corpus source, release information and licence are documented in [data/README.md](data/README.md).

| Split | Sentences | Tokens |
| --- | ---: | ---: |
| Training | 13,813 | 263,777 |
| Development | 799 | 12,480 |
| Test | 977 | 16,499 |
| Total | 15,589 | 292,756 |

The training vocabulary contains 49,498 distinct case-sensitive word forms. Known words are those observed in the training data, while unknown words are absent from it. Known words are further divided into singletons (training frequency one) and frequent words (training frequency two or more).

The training split was used to estimate model parameters. The development split was used for preliminary evaluation, and the final comparison used the test split. A pretrained spaCy model was explored during the initial demonstration, but it was excluded from the controlled comparison.

## 3. Models

### 3.1 Most Frequent Tag baseline

The baseline assigns each word its most frequently observed POS tag in the training set. If a word has not occurred in the training set, the model assigns NOUN, the globally most frequent training tag.

The model is simple and makes strong use of lexical memorisation, but the prediction for a form is independent of its neighbouring words.

### 3.2 Hidden Markov Model

The first-order HMM estimates transition probabilities between successive POS tags and emission probabilities linking tags to word forms. It selects a tag sequence by maximising the product of transition and emission probabilities, including sentence-boundary transitions. In implementation, probabilities are represented in logarithmic form, and the Viterbi algorithm is used for efficient decoding.

Additive smoothing with alpha = 0.1 avoids zero probabilities. Word forms observed only once in training (34,334 distinct forms) are mapped to a shared unknown-word symbol, leaving 15,164 retained vocabulary entries. Unseen forms are mapped to the same symbol during prediction. This design can generalise beyond memorised forms but also discards lexical distinctions among singleton words.

The HMM configuration was fixed before the test evaluation.

## 4. Results

The evaluation metric is token-level accuracy: the number of predicted tags that match the gold tags divided by the number of evaluated tokens.

| Development set | MFT | HMM |
| --- | ---: | ---: |
| Overall | 89.26% | 88.81% |
| Known words | 94.24% | 92.85% |
| Unknown words | 46.83% | 54.46% |

| Test set | Tokens | MFT | HMM | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Overall | 16,499 | 88.69% | 88.42% | -0.27 |
| Known | 14,567 | 94.39% | 92.71% | -1.68 |
| Unknown | 1,932 | 45.70% | 56.06% | +10.35 |
| Known singleton | 792 | 92.05% | 52.27% | -39.77 |
| Known frequent | 13,775 | 94.53% | 95.03% | +0.51 |

Differences are computed from unrounded proportions. On the test set, both models correctly tagged 13,739 tokens; both were incorrect on 1,017. The HMM corrected 849 baseline errors but introduced 894 errors on tokens that the baseline tagged correctly. Thus, the baseline correctly tagged 45 more tokens overall.

The frequency-specific breakdown clarifies this difference. Relative to the baseline, the HMM correctly tagged 200 additional unknown tokens and 70 additional known frequent tokens, but 315 fewer known singleton tokens. The overall result therefore conceals substantial differences in behaviour across word-frequency groups.

## 5. Linguistic error analysis

### 5.1 Contextual disambiguation

In the training data, the form *das* is tagged DET 1,463 times, PRON 251 times and SCONJ 15 times. The baseline consequently always predicts DET for this form. On the test set, 36 occurrences of lowercase *das* have PRON as the gold label; the baseline misses all 36, whereas the HMM correctly tags 28.

More generally, PRON-to-DET errors decrease from 131 for the baseline to 39 for the HMM. The HMM can distinguish some contextual uses of ambiguous forms, although it still makes errors. For example, it does not resolve every pronominal use of *das*.

### 5.2 Unknown words and noun identification

The baseline defaults to NOUN when it encounters unseen words. This is sometimes correct, but it prevents the model from identifying unseen verbs, adjectives and other categories. The HMM can use contextual probabilities to predict alternative tags. Selected test examples include *abwarten* (VERB) and *herzlich* (ADJ according to the corpus annotation).

However, NOUN-to-PROPN errors increase from 109 in the baseline to 480 in the HMM. Of the 480 HMM errors of this type, 268 concern unseen forms and 92 concern known singletons. These examples are consistent with a limitation of the shared unknown-word representation, although they do not establish causation.

German word formation offers potential features for improving this behaviour. For example, the unseen noun *Zuverlässlichkeit* was correctly assigned NOUN by the baseline but incorrectly assigned PROPN by the HMM; the nominal suffix *-keit* may provide useful evidence for a more detailed unknown-word model. German capitalisation alone cannot reliably distinguish common nouns from proper nouns, because both can be capitalised.

### 5.3 Other confusions

The HMM also confuses VERB and AUX, and both systems can misclassify particles and other ambiguous forms. Such errors suggest that short-range contextual evidence may be insufficient for some distinctions. The error examples were selected to illustrate particular phenomena and are not a random sample of all mistakes.

## 6. Limitations and future work

The study is limited to one German treebank and two models. The HMM combines contextual transitions, smoothing and rare-word mapping, so the experiment cannot isolate the effect of each design choice. No statistical significance test was performed. The comparison also uses gold token boundaries rather than evaluating an end-to-end tagging pipeline on raw text.

A possible follow-up would be to compare rare-word cutoffs and replace the shared unknown symbol with classes representing morphology, capitalisation or numerical patterns. These design choices should be selected on development data and evaluated using a separate held-out test set. Per-tag precision, recall and F1 could complement the accuracy analysis.

## 7. Conclusion

The HMM did not outperform the lexical baseline in overall accuracy. Nevertheless, it showed an advantage on unknown words and certain contextual ambiguities. The poor HMM performance on training singletons demonstrates why detailed error analysis is necessary when assessing NLP models.

The project connects grammatical categories, word formation and contextual ambiguity with probability estimation, sequence decoding and empirical evaluation. It provides a foundation for further study of computational approaches to linguistic structure.

## Source and learning note

- Universal Dependencies German-GSD: https://universaldependencies.org/treebanks/de_gsd/index.html
- Dataset repository and licensing information: https://github.com/UniversalDependencies/UD_German-GSD

The project is an educational exercise. AI-assisted guidance was used for implementation and documentation; the experiments were executed in the project author's local environment. The quantitative results are taken from those experiments.
