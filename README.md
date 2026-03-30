# March Madness Predictor 🏀

A logistic regression model that predicts NCAA Tournament game outcomes 
with **0.7835 AUROC** — built from scratch with custom feature engineering 
on Kaggle's official March Madness dataset.

## How It Works

Rather than relying on simple stats, the model engineers 18 custom features 
capturing what actually wins tournament games, then scores each feature 
individually by AUROC and uses those scores as weights before feeding into 
a logistic regression with 5-fold cross validation.

## Features

| Feature | Individual AUROC |
|---------|-----------------|
| Massey rank differential (POM, DOL, SAG, WOL) | 0.7790 |
| Average tournament round reached (5yr lookback) | 0.7097 |
| Seed differential | 0.7731 |
| Tournament experience differential | 0.6945 |
| Scoring differential | 0.6269 |
| Assist differential | 0.6189 |
| FG% differential | 0.6119 |
| + 11 additional features | — |

## Model Results

| C (regularization) | AUROC | Accuracy | F1 |
|-------------------|-------|----------|----|
| 0.001 | 0.7722 | 69.97% | 0.6912 |
| 0.01 | 0.7728 | 69.90% | 0.6916 |
| 0.1 | 0.7758 | 69.97% | 0.6940 |
| 1 | 0.7804 | 70.91% | 0.7063 |
| 10 | 0.7829 | 70.33% | 0.6978 |
| **100** | **0.7835** | **70.26%** | **0.6982** |

## Key Findings

- **Massey rank differential** is the single strongest predictor (AUROC: 0.7790),
  suggesting composite ranking systems capture most predictive signal alone
- **Offensive collapse flag** carries the highest model coefficient (+9.41) despite 
  low individual AUROC — when a team's scoring drops sharply late in the season 
  it's a strong tournament failure signal, likely capturing unreported injuries 
  or key player loss
- **Tournament experience** (appearances + avg round reached) outperforms most 
  raw statistical features, suggesting playoff pedigree matters beyond regular 
  season performance

## Sample Prediction
```
============================================================
  Matchup:          Ohio State (#8) vs TCU (#9)
  Predicted winner: Ohio State
  Ohio State win prob: 64.6%
  TCU win prob: 35.4%
============================================================
```
*TCU won. Upsets happen — that's March Madness.*

## Running a Prediction

Fill `input.csv` with two rows of team stats then run:
```bash
python predict.py input.csv
```

## Stack
- Python, scikit-learn, pandas, numpy
- Kaggle March Madness dataset (2003–2026)
