# VeriNews AI / TruthCheck – Model v2 Evaluation Report

## 1. Summary & Artifacts
- **Selected v2 Classifier:** `LinearSVC (calibrated, balanced)` (with `TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)`)
- **Training / Held-Out Split:** 80% train (`116219` rows) / 20% held-out test (`29055` rows), stratified by `source_dataset + label`.
- **Saved Artifacts:** `model/model_v2.pkl` and `model/vectorizer_v2.pkl` (original `model/model.pkl` and `model/vectorizer.pkl` left untouched).
- **Label Mapping Note:** `data/combined_news.csv` stores `0 = real, 1 = fake`; `retrain_and_evaluate.py` maps this to `app.py`'s runtime binary convention (`1 = Real, 0 = Fake`) so `model_v2.pkl` is drop-in compatible with `model.pkl`.

## 2. Classifier Comparison (Combined 20% Held-Out Test Set)

| Classifier | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| LogisticRegression (balanced) | 0.8754 (87.54%) | 0.9036 | 0.8938 | 0.8987 |
| LinearSVC (calibrated, balanced) | 0.8809 (88.09%) | 0.8849 | 0.9282 | 0.9060 |
| PassiveAggressive (calibrated) | 0.8645 (86.45%) | 0.8635 | 0.9274 | 0.8943 |

## 3. Old (v1: ISOT-only) vs New (v2: Multi-Dataset) Comparison on Held-Out Test Data

| Dataset Subset | Held-Out Rows | Old v1 Acc | Old v1 F1 | New v2 Acc | New v2 F1 | New v2 Prec | New v2 Rec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `constraint_covid` | 1586 | 49.62% | 0.2808 | 81.72% | 0.8408 | 0.7761 | 0.9174 |
| `fakenewsnet_gossipcop` | 3821 | 26.96% | 0.1335 | 80.61% | 0.8754 | 0.8659 | 0.8850 |
| `fakenewsnet_politifact` | 148 | 61.49% | 0.3871 | 72.97% | 0.7403 | 0.6786 | 0.8143 |
| `ifnd` | 9361 | 50.39% | 0.4611 | 90.94% | 0.9344 | 0.9195 | 0.9498 |
| `isot` | 7764 | 98.40% | 0.9852 | 95.16% | 0.9566 | 0.9258 | 0.9895 |
| `liar` | 1513 | 48.78% | 0.3844 | 61.80% | 0.6922 | 0.6360 | 0.7593 |
| `welfake` | 4862 | 54.03% | 0.3928 | 87.95% | 0.8919 | 0.8946 | 0.8893 |
| **Overall Combined** | **29055** | **60.68%** | **0.5669** | **88.09%** | **0.9060** | **0.8849** | **0.9282** |

## 4. Cross-Dataset Generalisation Tests (Train on Some, Test on Completely Unseen Dataset)

| Experiment | Train Rows | Unseen Test Rows | Accuracy | Precision | Recall | F1 Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train: ISOT + WELFake -> Test: Unseen IFND (Indian) | 63127 | 46805 | 34.47% | 0.8246 | 0.0451 | 0.0855 |
| Train: ISOT + WELFake -> Test: Unseen Constraint COVID | 63127 | 7932 | 47.44% | 0.5085 | 0.0500 | 0.0911 |
| Train: IFND + WELFake + COVID + LIAR -> Test: Unseen ISOT | 86607 | 38819 | 79.24% | 0.7744 | 0.8678 | 0.8184 |
| Train: ISOT + IFND + COVID + LIAR -> Test: Unseen WELFake | 101118 | 24308 | 50.95% | 0.6412 | 0.2788 | 0.3886 |

## 5. Datasets Used (Sources, Licences & Label Mapping)

| Dataset | Source | Licence | Original Labels -> Standardized (`0=real, 1=fake`) | Cleaned Rows Kept |
| :--- | :--- | :--- | :--- | ---: |
| ISOT | Local `data/Fake.csv` & `data/True.csv` | Academic / Kaggle | `True.csv -> 0`, `Fake.csv -> 1` | 38,819 |
| WELFake | Zenodo record `4561253` (`WELFake_Dataset.csv`) | `CC-BY-4.0` | `0 -> 0 (real)`, `1 -> 1 (fake)` | 24,308 |
| IFND (Indian Fake News) | `divyani-22/fake-news-detector/IFND.csv` (mirror of Sharma & Garg 2021) | Academic (no LICENSE file in mirror repo) | `TRUE -> 0`, `Fake -> 1` | 46,805 |
| LIAR | UCSB `liar_dataset.zip` (Wang, ACL 2017) | Academic benchmark | `true, mostly-true -> 0`; `false, pants-fire -> 1`; `half-true, barely-true` excluded | 7,562 |
| Constraint COVID-19 | `diptamath/covid_fake_news` (AAAI 2021) | `MIT` | `real -> 0`, `fake -> 1` | 7,932 |
| FakeNewsNet (PolitiFact & GossipCop) | `KaiDMML/FakeNewsNet` on GitHub | Academic (no LICENSE file in repo) | `real -> 0`, `fake -> 1` | 19,848 |

## 6. Cleaning Steps Applied (`utils.clean_text` & `prepare_datasets.py`)
- Removed leading/inline news-agency datelines (e.g., `WASHINGTON (Reuters) - `) and wire tags (`(Reuters)`, `(AP)`, `(PTI)`, `(ANI)`, `(IANS)`, etc.).
- Removed dataset-specific giveaways: leading `Fact Check:`, `Fact Checked:`, `Fake Alert:`, `Fake:`, `False:`, `Viral:`, `Watch:`, `Video:` prefixes; `Alt News`, `Boom Live`, `Getty Images`, `21st Century Wire`, `Featured image via ...`, `Photo by ...`, Twitter `RT @user:` and `@mentions`.
- Stripped URLs, lowercased text, stripped punctuation/numbers, and removed scikit-learn English stopwords.
- Dropped rows with `< 25` raw chars, `< 5` cleaned words, and exact cleaned-text duplicates (`63,456` duplicates removed, mostly ISOT/WELFake overlap).

## 7. Known Limitations & Why Scores Are Lower Than ISOT Alone
- **Why overall/cross-dataset scores are lower than ISOT's 98.11%:** ISOT articles share strong stylistic uniformity (long Reuters-style US political text vs sensational blog posts). Combining 7 diverse datasets mixes short claims (LIAR, 1–2 sentences), tweets (Constraint COVID), Indian news headlines (IFND), celebrity titles (GossipCop), and long articles (ISOT/WELFake).
- **Cross-dataset domain shift:** As shown in Section 4, training only on US/general news (`ISOT + WELFake`) drops heavily when tested cold on unseen Indian headlines (`IFND`) or health tweets (`Constraint`), proving why including varied training data (`v2`) is necessary.
- **Headline vs full-article mismatch:** IFND and FakeNewsNet provide headlines/statements rather than full article bodies, which still limits confidence on long non-political or specialized articles.
- **Non-English reliance on translation:** Non-English inputs still depend on machine translation to English before reaching `model_v2.pkl`.
