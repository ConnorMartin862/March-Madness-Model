import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.base import clone
from model import clf_final, scaler, weights, feature_cols, X



def predict_matchup(input_csv):
    matchup = pd.read_csv(input_csv)
    assert len(matchup) == 2, "Input file must have exactly two rows"

    t1 = matchup.iloc[0]
    t2 = matchup.iloc[1]

    EPS = 1e-6

    feats = {
        'seed_diff':        t1['Seed']       - t2['Seed'],
        'momentum_diff':    t1['Momentum']   - t2['Momentum'],
        'streak_diff':      t1['Streak']     - t2['Streak'],
        'score_diff':       t1['Score']      - t2['Score'],
        'fg_pct_diff':      t1['FGM']/(t1['FGA']+EPS) - t2['FGM']/(t2['FGA']+EPS),
        'fg3_pct_diff':     t1['FGM3']/(t1['FGA3']+EPS) - t2['FGM3']/(t2['FGA3']+EPS),
        'ft_pct_diff':      t1['FTM']/(t1['FTA']+EPS) - t2['FTM']/(t2['FTA']+EPS),
        'reb_diff':         (t1['OR']+t1['DR']) - (t2['OR']+t2['DR']),
        'ast_diff':         t1['Ast']        - t2['Ast'],
        'to_diff':          t1['TO']         - t2['TO'],
        'stl_diff':         t1['Stl']        - t2['Stl'],
        'blk_diff':         t1['Blk']        - t2['Blk'],
        'experience_diff':  t1['Experience'] - t2['Experience'],
        'avg_round_diff':   t1['AvgRound']   - t2['AvgRound'],
        'off_trend_diff':   t1['OffTrend']   - t2['OffTrend'],
        'def_trend_diff':   -(t1['DefTrend'] - t2['DefTrend']),
        'off_collapse':     1 if t1['OffTrend'] < -2 else 0,
        'massey_rank_diff': t1['MasseyRank'] - t2['MasseyRank'],
    }

    # Assemble into array matching feature_cols order
    X_input = np.array([[feats[f] for f in feature_cols]])

    # Impute any NaN with training medians
    for i in range(X_input.shape[1]):
        if np.isnan(X_input[0, i]):
            col = X[:, i]
            X_input[0, i] = np.nanmedian(col)

    # Apply feature weights then scale
    X_input_weighted = X_input * weights
    X_input_scaled   = scaler.transform(X_input_weighted)

    # Predict
    prob = clf_final.predict_proba(X_input_scaled)[0]
    pred = clf_final.predict(X_input_scaled)[0]

    name1  = t1['Name']
    name2  = t2['Name']
    winner = name1 if pred == 1 else name2

    print("\n" + "="*60)
    print(f"  Matchup:          {name1} (#{t1['Seed']}) vs {name2} (#{t2['Seed']})")
    print(f"  Predicted winner: {winner}")
    print(f"  {name1} win prob: {prob[1]:.1%}")
    print(f"  {name2} win prob: {prob[0]:.1%}")
    print("="*60)

# Run it
predict_matchup('input.csv')