import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.base import clone

# ── Load files ────────────────────────────────────────────────────────────────
detailed = pd.read_csv('MRegularSeasonDetailedResults.csv')
tourney  = pd.read_csv('MNCAATourneyCompactResults.csv')
seeds    = pd.read_csv('MNCAATourneySeeds.csv')
regular  = pd.read_csv('MRegularSeasonCompactResults.csv')
teams    = pd.read_csv('MTeams.csv')
massey = pd.read_csv('MMasseyOrdinals.csv')

# ── Season averages ───────────────────────────────────────────────────────────
stat_cols = ['FGM','FGA','FGM3','FGA3','FTM','FTA','OR','DR','Ast','TO','Stl','Blk']

w = detailed.copy()
l = detailed.copy()
w['TeamID'] = detailed['WTeamID']
l['TeamID']  = detailed['LTeamID']
w['Score']   = detailed['WScore']
l['Score']   = detailed['LScore']
for col in stat_cols:
    w[col] = detailed[f'W{col}']
    l[col] = detailed[f'L{col}']

all_games  = pd.concat([w, l])[['Season','TeamID','Score'] + stat_cols]
team_stats = all_games.groupby(['Season','TeamID']).mean().reset_index()
team_stats = team_stats.set_index(['Season','TeamID'])

# ── Seeds ─────────────────────────────────────────────────────────────────────
def parse_seed(s):
    return int(''.join(filter(str.isdigit, s)))

seeds['SeedNum'] = seeds['Seed'].apply(parse_seed)
seed_lookup = seeds.set_index(['Season','TeamID'])['SeedNum']

# ── Momentum ───────────────────────────────────────────────────────────────────
def compute_momentum(regular, lookback=5, last_game_loss_weight=0.25):
    """
    Recency-weighted momentum over last `lookback` games.
    The most recent game gets weight=lookback, second most recent=lookback-1, etc.
    But if the most recent game was a loss, its penalty is reduced by last_game_loss_weight.
    So instead of -5 for a loss, it gets -5 * 0.25 = -1.25
    """
    momentum = {}
    all_teams = pd.concat([
        regular[['Season','WTeamID']].rename(columns={'WTeamID':'TeamID'}),
        regular[['Season','LTeamID']].rename(columns={'LTeamID':'TeamID'}),
    ]).drop_duplicates()

    for _, row in all_teams.iterrows():
        season, team = row['Season'], row['TeamID']
        games = regular[
            (regular['Season'] == season) &
            ((regular['WTeamID'] == team) | (regular['LTeamID'] == team))
        ].sort_values('DayNum')

        last_n  = games.tail(lookback)
        results = ['W' if g['WTeamID'] == team else 'L'
                   for _, g in last_n.iterrows()]

        score = 0
        for i, result in enumerate(reversed(results)):
            weight = lookback - i   # 5, 4, 3, 2, 1
            if i == 0 and result == 'L':
                # Most recent game was a loss — soften the penalty
                score -= weight * 0.1
            else:
                score += weight if result == 'W' else -weight

        momentum[(season, team)] = score

    return momentum

print("Computing momentum scores...")
momentum_lookup = compute_momentum(regular, lookback=5, last_game_loss_weight=0.25)

# ── Feature builder ───────────────────────────────────────────────────────────
EPS = 1e-6

# ── Streaks ───────────────────────────────────────────────────────────────────
def compute_all_streaks(regular):
    streaks = {}
    all_teams = pd.concat([
        regular[['Season','WTeamID']].rename(columns={'WTeamID':'TeamID'}),
        regular[['Season','LTeamID']].rename(columns={'LTeamID':'TeamID'}),
    ]).drop_duplicates()

    for _, row in all_teams.iterrows():
        season, team = row['Season'], row['TeamID']
        games = regular[
            (regular['Season'] == season) &
            ((regular['WTeamID'] == team) | (regular['LTeamID'] == team))
        ].sort_values('DayNum')

        streak, last = 0, None
        for _, g in games.iterrows():
            result = 'W' if g['WTeamID'] == team else 'L'
            if result == last:
                streak += 1 if result == 'W' else -1
            else:
                streak = 1 if result == 'W' else -1
            last = result
        streaks[(season, team)] = streak
    return streaks

print("Computing streaks...")
streak_lookup = compute_all_streaks(regular)

# ── Tournament experience ─────────────────────────────────────────────────────
def compute_tournament_experience(tourney, seeds, lookback=5):
    """
    For each (season, team), look at the prior `lookback` seasons and compute:
    - appearances: how many tournaments they appeared in
    - avg_round: average round reached (0 if didn't appear)
    """
    # First build a round reached lookup from tourney results
    # Round is inferred from DayNum as per the dataset description
    def daynum_to_round(daynum):
        if daynum in [134, 135]: return 0   # play-in
        if daynum in [136, 137]: return 1   # round of 64
        if daynum in [138, 139]: return 2   # round of 32
        if daynum in [143, 144]: return 3   # sweet 16
        if daynum in [145, 146]: return 4   # elite 8
        if daynum == 152:        return 5   # final four
        if daynum == 154:        return 6   # championship
        return 1  # default to round 1

    # Build (season, team) -> max round reached
    round_reached = {}
    for _, row in tourney.iterrows():
        season  = row['Season']
        winner  = row['WTeamID']
        loser   = row['LTeamID']
        round_n = daynum_to_round(row['DayNum'])

        # Winner advances, so their max round is at least round_n + 1
        # Loser's max round is round_n
        round_reached[(season, loser)]  = max(
            round_reached.get((season, loser), 0), round_n)
        round_reached[(season, winner)] = max(
            round_reached.get((season, winner), 0), round_n + 1)

    # Now for each (season, team), look back over prior seasons
    all_seasons = sorted(tourney['Season'].unique())
    experience  = {}

    # Get all teams that ever appeared in tournament
    all_tourney_teams = set(zip(tourney['Season'], tourney['WTeamID'])) | \
                        set(zip(tourney['Season'], tourney['LTeamID']))

    # Get all teams that appear in seeds (includes first round exits)
    all_seed_teams = set(zip(seeds['Season'], seeds['TeamID']))

    for season in all_seasons:
        # All teams in this tournament
        this_season_teams = {t for s, t in all_seed_teams if s == season}

        for team in this_season_teams:
            prior_seasons = [s for s in all_seasons 
                           if season - lookback <= s < season]

            appearances = sum(1 for s in prior_seasons 
                            if (s, team) in all_seed_teams)
            avg_round   = np.mean([round_reached.get((s, team), 0) 
                                  for s in prior_seasons]) if prior_seasons else 0

            experience[(season, team)] = {
                'appearances': appearances,
                'avg_round':   avg_round
            }

    return experience

print("Computing tournament experience...")
experience_lookup = compute_tournament_experience(tourney, seeds, lookback=5)


def compute_trends(regular, lookback=12):
    """
    For each (season, team), fit a linear trend over their last `lookback` games
    for both offensive and defensive performance.
    Positive offensive trend = scoring more over time (good)
    Negative defensive trend = allowing fewer points over time (good)
    """
    trends = {}
    all_teams = pd.concat([
        regular[['Season','WTeamID']].rename(columns={'WTeamID':'TeamID'}),
        regular[['Season','LTeamID']].rename(columns={'LTeamID':'TeamID'}),
    ]).drop_duplicates()

    for _, row in all_teams.iterrows():
        season, team = row['Season'], row['TeamID']
        games = regular[
            (regular['Season'] == season) &
            ((regular['WTeamID'] == team) | (regular['LTeamID'] == team))
        ].sort_values('DayNum')

        last_n = games.tail(lookback)

        if len(last_n) < 3:  # need at least 3 games to fit a trend
            trends[(season, team)] = {'off_trend': 0, 'def_trend': 0}
            continue

        # Points scored and allowed per game
        points_scored  = []
        points_allowed = []
        for _, g in last_n.iterrows():
            if g['WTeamID'] == team:
                points_scored.append(g['WScore'])
                points_allowed.append(g['LScore'])
            else:
                points_scored.append(g['LScore'])
                points_allowed.append(g['WScore'])

        x = np.arange(len(points_scored))

        # Fit linear slope — positive means improving over time
        off_slope = np.polyfit(x, points_scored,  1)[0]
        def_slope = np.polyfit(x, points_allowed, 1)[0]

        trends[(season, team)] = {
            'off_trend': off_slope,   # positive = scoring more lately (good)
            'def_trend': def_slope,   # negative = allowing fewer points lately (good)
        }

    return trends

print("Computing trends...")
trend_lookup = compute_trends(regular, lookback=12)

# ── Massey Ordinals feature ───────────────────────────────────────────────────
target_systems = ['POM', 'DOL', 'SAG', 'WOL']

# Filter to final pre-tournament rankings only
massey_filtered = massey[
    (massey['RankingDayNum'] == 133) &
    (massey['SystemName'].isin(target_systems)) &
    (massey['Season'].isin(range(2003, 2027)))
]

# Build lookup: (Season, TeamID, SystemName) -> OrdinalRank
massey_lookup = massey_filtered.set_index(
    ['Season', 'TeamID', 'SystemName']
)['OrdinalRank']

# Average rank across all available systems for a given (season, team)
def get_avg_rank(season, team_id):
    ranks = []
    for system in target_systems:
        try:
            rank = massey_lookup.loc[(season, team_id, system)]
            ranks.append(rank)
        except KeyError:
            pass  # system not available for this season/team
    return np.mean(ranks) if ranks else np.nan

# Precompute for all tourney teams to avoid repeated lookups
print("Computing Massey rankings...")
tourney_teams = pd.concat([
    tourney[tourney['Season'] >= 2003][['Season','WTeamID']].rename(columns={'WTeamID':'TeamID'}),
    tourney[tourney['Season'] >= 2003][['Season','LTeamID']].rename(columns={'LTeamID':'TeamID'}),
]).drop_duplicates()

massey_avg = {}
for _, row in tourney_teams.iterrows():
    key = (row['Season'], row['TeamID'])
    massey_avg[key] = get_avg_rank(row['Season'], row['TeamID'])

print(f"Computed rankings for {len(massey_avg)} team-seasons")
print(f"Missing: {sum(1 for v in massey_avg.values() if np.isnan(v))}")


# ── Update feature builder ────────────────────────────────────────────────────
def build_features(season, t1, t2):
    if (season, t1) not in team_stats.index or (season, t2) not in team_stats.index:
        return None
    s1 = team_stats.loc[(season, t1)]
    s2 = team_stats.loc[(season, t2)]

    seed1 = seed_lookup.get((season, t1), 8)
    seed2 = seed_lookup.get((season, t2), 8)

    exp1  = experience_lookup.get((season, t1), {'appearances': 0, 'avg_round': 0})
    exp2  = experience_lookup.get((season, t2), {'appearances': 0, 'avg_round': 0})

    t1_trends = trend_lookup.get((season, t1), {'off_trend': 0, 'def_trend': 0})
    t2_trends = trend_lookup.get((season, t2), {'off_trend': 0, 'def_trend': 0})

    rank1 = massey_avg.get((season, t1), np.nan)
    rank2 = massey_avg.get((season, t2), np.nan)

    return {
        'seed_diff':        seed1 - seed2,
        'massey_rank_diff': rank1 - rank2,
        'momentum_diff':    momentum_lookup.get((season, t1), 0) -
                            momentum_lookup.get((season, t2), 0),
        'streak_diff':      streak_lookup.get((season, t1), 0) - 
                            streak_lookup.get((season, t2), 0),
        'score_diff':       s1['Score']  - s2['Score'],
        'off_trend_diff': t1_trends['off_trend'] - t2_trends['off_trend'],
        'def_trend_diff': -(t1_trends['def_trend'] - t2_trends['def_trend']),
        'off_collapse': 1 if t1_trends['off_trend'] < -2 else 0,
        'fg_pct_diff':      s1['FGM']/(s1['FGA']+EPS)   - s2['FGM']/(s2['FGA']+EPS),
        'fg3_pct_diff':     s1['FGM3']/(s1['FGA3']+EPS) - s2['FGM3']/(s2['FGA3']+EPS),
        'ft_pct_diff':      s1['FTM']/(s1['FTA']+EPS)   - s2['FTM']/(s2['FTA']+EPS),
        'reb_diff':         (s1['OR']+s1['DR']) - (s2['OR']+s2['DR']),
        'ast_diff':         s1['Ast'] - s2['Ast'],
        'to_diff':          s1['TO']  - s2['TO'],
        'stl_diff':         s1['Stl'] - s2['Stl'],
        'blk_diff':         s1['Blk'] - s2['Blk'],
        # New features
        'experience_diff':  exp1['appearances'] - exp2['appearances'],
        'avg_round_diff':   exp1['avg_round']   - exp2['avg_round'],
    }

# ── Build matchup table ───────────────────────────────────────────────────────
matchup_rows = []
for _, row in tourney[tourney['Season'] >= 2003].iterrows():
    season, winner, loser = row['Season'], row['WTeamID'], row['LTeamID']
    feats = build_features(season, winner, loser)
    if feats is None:
        continue
    matchup_rows.append({
        'Season':   season,
        'TeamA_ID': winner,
        'TeamB_ID': loser,
        'Result':   1,
        **feats
    })

matchup_df = pd.DataFrame(matchup_rows)

# Randomly flip ~50% so model sees losses too
np.random.seed(42)
feature_cols = ['seed_diff', 'momentum_diff', 'streak_diff', 'score_diff',
                'fg_pct_diff', 'fg3_pct_diff', 'ft_pct_diff',
                'reb_diff', 'ast_diff', 'to_diff', 'stl_diff', 'blk_diff',
                'experience_diff', 'avg_round_diff', 'off_trend_diff', 'def_trend_diff',
                'off_collapse', 'massey_rank_diff']

X_raw = matchup_df[feature_cols].values.copy()
y     = matchup_df['Result'].values.copy()

# Now flipping is just negating everything — no special swap logic needed
flip_mask        = np.random.rand(len(matchup_df)) > 0.5
X_raw[flip_mask] = -X_raw[flip_mask]
y[flip_mask]     = -1

# Impute + normalize
for i in range(X_raw.shape[1]):
    col = X_raw[:, i]
    col[np.isnan(col)] = np.nanmedian(col)

scaler = MinMaxScaler()
X      = scaler.fit_transform(X_raw)

print(f"Matchup table shape: {X.shape}, label balance: {np.mean(y == 1):.2f}")

# ── Step 1: Score each feature individually ───────────────────────────────────
print("\n" + "="*60)
print("Feature predictiveness (individual AUROC scores):")
print("="*60)

feature_scores = {}
for i, fname in enumerate(feature_cols):
    # AUROC of this single feature against labels
    # use absolute value since direction depends on which team is t1
    score = roc_auc_score(y, X[:, i])
    # reflect scores below 0.5 (just means feature is flipped)
    score = max(score, 1 - score)
    feature_scores[fname] = score
    print(f"  {fname:20s}: {score:.4f}")

# ── Step 2: Use scores as feature weights ─────────────────────────────────────
# Multiply each feature column by its predictiveness score
weights       = np.array([feature_scores[f] for f in feature_cols])
X_weighted    = X * weights  # broadcast across rows

print(f"\nFeature weights: {dict(zip(feature_cols, weights.round(4)))}")

# ── Step 3: K-fold CV + final model ───────────────────────────────────────────
C_range = [0.001, 0.01, 0.1, 1, 10, 100]
metrics = ['auroc', 'accuracy', 'f1_score']
k       = 5
skf     = StratifiedKFold(n_splits=k, shuffle=False)

best_score, best_C = -np.inf, None

print("\n" + "="*60)
print("K-Fold Cross Validation Results:")
print("="*60)

for C in C_range:
    clf = LogisticRegression(
        C=C,
        solver='lbfgs',
        fit_intercept=False,
        max_iter=1000,
        random_state=42
    )
    fold_scores = {m: [] for m in metrics}

    for train_idx, val_idx in skf.split(X_weighted, y):
        fold = clone(clf)
        fold.fit(X_weighted[train_idx], y[train_idx])
        y_pred   = fold.predict(X_weighted[val_idx])
        y_scores = fold.decision_function(X_weighted[val_idx])

        fold_scores['auroc'].append(roc_auc_score(y[val_idx], y_scores))
        fold_scores['accuracy'].append(accuracy_score(y[val_idx], y_pred))
        fold_scores['f1_score'].append(f1_score(y[val_idx], y_pred, pos_label=1))

    mean_scores = {m: np.mean(fold_scores[m]) for m in metrics}
    print(f"  C={C:<8} | AUROC={mean_scores['auroc']:.4f} "
          f"Accuracy={mean_scores['accuracy']:.4f} "
          f"F1={mean_scores['f1_score']:.4f}")

    if mean_scores['auroc'] > best_score:
        best_score, best_C = mean_scores['auroc'], C

print(f"\nBest: C={best_C}, AUROC={best_score:.4f}")

# ── Final model on all data ────────────────────────────────────────────────────
clf_final = LogisticRegression(
    C=best_C,
    solver='lbfgs',
    fit_intercept=False,
    max_iter=1000,
    random_state=42
)
clf_final.fit(X_weighted, y)

print("\n" + "="*60)
print("Final model feature coefficients:")
print("="*60)
for fname, coef, weight in sorted(
    zip(feature_cols, clf_final.coef_[0], weights),
    key=lambda x: abs(x[1]), reverse=True
):
    print(f"  {fname:20s}: coef={coef:+.4f}  individual_auroc={weight:.4f}")

print("\n" + "="*60)
print("Final Combined Model — K-Fold CV Results")
print("="*60)
print(f"  AUROC    : {best_score:.4f}")
print(f"\nFinal model trained on full dataset — ready for 2026 predictions")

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