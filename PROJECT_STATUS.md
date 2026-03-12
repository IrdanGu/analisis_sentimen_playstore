# Project Status Documentation

## 1. Project Overview

This project builds a 3-class sentiment analysis pipeline for Indonesian Google Play Store reviews:

- `positif`
- `netral`
- `negatif`

Main app used for the current pipeline:

- `com.tokopedia.tkpd`

Main objective:

- scrape review data independently from Google Play Store
- clean and preprocess Indonesian text
- train deep learning models (BiLSTM / CNN + BiLSTM)
- reach the best possible accuracy while keeping the workflow reproducible

## 2. Current Project State

Current implementation already covers the full pipeline:

1. Scrape raw reviews from Google Play Store
2. Deduplicate reviews
3. Create weak labels from star ratings
4. Refine noisy 3-star labels with text-based heuristics
5. Save processed datasets
6. Train 3 experiment schemes
7. Save model, tokenizer, label encoder, plots, and reports

Main source files:

- `src/scraper_play_store.py`
- `src/analisis_sentimen_BiLSTM.py`
- `src/resources/slang_map.json`
- `src/resources/stopwords_id.txt`
- `src/resources/label_refinement_rules.json`

## 3. Data Status

Current real data status for Tokopedia:

| Item | Value |
| --- | --- |
| Raw scraped reviews | 30,000 |
| Deduplicated reviews | 23,174 |
| Final sampled dataset | 10,000 |
| Label changes after refinement | 596 |

Label distribution:

| Stage | Negatif | Netral | Positif |
| --- | ---: | ---: | ---: |
| Rating-based before dedup | 12,908 | 1,608 | 15,232 |
| Rating-based after dedup | 12,606 | 1,499 | 9,069 |
| After heuristic refinement | 13,200 | 903 | 9,071 |
| Final sampled dataset | 4,549 | 903 | 4,548 |

Important note:

- Almost all refined labels came from `3-star -> negatif`
- Only 2 refined labels moved from `3-star -> positif`

## 4. Problems We Face

### A. Weak Labels Are Noisy

The original labels come from star ratings, not from manual sentiment annotation.
This creates a major issue:

- many `3-star` reviews are actually complaints
- some reviews contain mixed sentiment
- some reviews are feature requests, not clear sentiment

This is the biggest reason why model performance is still far from the original `>92% train and test` target.

### B. Neutral Class Is the Hardest Class

The `netral` class is:

- much smaller than `positif` and `negatif`
- semantically blurry
- often mixed with complaint/request language

As a result:

- when `class_weight` is enabled, model can detect neutral more often, but total accuracy drops
- when `class_weight` is disabled, total accuracy rises, but neutral predictions may collapse

### C. Data Imbalance Is Still Large

Even after using all deduplicated data, the refined class distribution is still heavily skewed:

- `negatif`: 13,200
- `netral`: 903
- `positif`: 9,071

So the project still faces a tradeoff between:

- higher overall accuracy
- better class coverage, especially for `netral`

### D. Train/Test Target Is Still Not Met

The project has improved a lot, but the current best result still does not reach:

- `>92% train accuracy`
- `>92% test accuracy`

## 5. What Has Already Been Done

### Done in Data Pipeline

- standardized work on `.venv`
- implemented CLI scraper with batched scraping and `continuation_token`
- saved raw dataset, dedup full dataset, and final sampled dataset
- added minimal text deduplication
- added heuristic label refinement for noisy `3-star` reviews
- added scrape summary JSON output

### Done in NLP Preprocessing

- lowercase normalization
- URL / mention / symbol cleanup
- repeated character compression
- Indonesian slang normalization
- stopword removal with negation preservation
- duplicate cleanup after preprocessing

### Done in Modeling

- implemented 3 experiment schemes
- BiLSTM 80/20
- BiLSTM regularized 70/30
- CNN + BiLSTM 80/20
- automatic artifact export
- best model export
- tokenizer and label encoder export
- history plot export
- classification report export

### Done in Validation

- smoke test on small dataset
- full scraping on real Tokopedia reviews
- repeated full training on processed datasets
- comparison between balanced final dataset and full deduplicated dataset
- comparison between weighted vs non-weighted CNN + BiLSTM

## 6. Current Best Results

Latest experiment summary:

| Experiment | Train Acc | Val Acc | Test Acc | Macro F1 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `exp1_bilstm_80_20` | 82.95% | 74.25% | 72.78% | 0.5940 | more balanced than best accuracy run |
| `exp2_bilstm_70_30` | 80.77% | 75.57% | 74.54% | 0.5950 | better class balance tradeoff |
| `exp3_cnn_bilstm_80_20` | 88.54% | 84.50% | 84.25% | 0.5662 | best overall accuracy, but neutral collapsed |

Interpretation:

- `exp3_cnn_bilstm_80_20` currently gives the highest test accuracy
- however, this model achieved that by effectively not predicting `netral` on the test set
- `exp2_bilstm_70_30` is lower in test accuracy, but is a safer option if class coverage matters more

## 7. What Is Not Done Yet

The following work is still incomplete:

- manual or semi-manual cleaning for the `netral` class
- a robust strategy to preserve neutral recall without sacrificing overall accuracy
- achieving the original `>92% train and test` target
- clear decision on which model is the "final" model:
  - highest accuracy model
  - or more balanced 3-class model

## 8. Recommended Next Work

Recommended next steps, in order:

1. Review and manually audit a subset of `3-star` reviews that remain `netral`
2. Build a stricter `netral` definition and remove low-confidence neutral samples
3. Try a 2-stage pipeline:
   - stage 1: `netral` vs `non-netral`
   - stage 2: `positif` vs `negatif`
4. Re-run experiments after neutral cleanup
5. Only after label quality is improved, continue tuning architecture

## 9. Output Files You Can Use

Main outputs currently available:

- `data/raw/tokopedia_full_raw.csv`
- `data/processed/tokopedia_full_dedup_full.csv`
- `data/processed/tokopedia_full_final.csv`
- `outputs/tokopedia_full_scrape_summary.json`
- `outputs/metrics_ringkasan_eksperimen.csv`
- `outputs/experiments/`
- `models/sentiment_model_best.keras`
- `models/tokenizer_best.pkl`
- `models/label_encoder_best.pkl`

## 10. Conclusion

This project is already functional end-to-end and no longer a boilerplate project.

The main challenge is no longer "how to train a model", but "how to improve label quality", especially for the neutral class.

So the project status today is:

- pipeline: done
- real data scraping: done
- preprocessing: done
- experiments: done
- artifact export: done
- target metric `>92%`: not done yet
- neutral class quality: not solved yet
