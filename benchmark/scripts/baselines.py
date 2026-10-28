"""
Reference models for the LAMAP cross-validation, and Kvamme's gain.

MAXENT
------
Maximum entropy as implemented by elapid (Anderson 2023), with its defaults:
linear, hinge and product features, regularisation multiplier 1.5, the
complementary log-log output, and the presence-background class weighting of
the reference Maxent software. elapid follows maxnet (Phillips et al. 2017)
in fitting MaxEnt as a penalised point-process regression. The score is the
cloglog output, which ranks cells as the raw exponent does.

LOGISTIC REGRESSION
-------------------
Sites against background, features standardised, L2 penalty with C = 1 and
balanced class weights so the background count does not set the intercept.

KVAMME'S GAIN
-------------
G = 1 - (share of the scored area flagged) / (share of held-out sites in it),
for the top q of the scoring population. Cells tied at the threshold are
flagged in proportion, so the flagged share is exactly q and a tied site
counts by its expected share under a random order of the tie. Without this, a
surface that saturates (LAMAP with all sites on Landsat gives about 29 % of
the land the same top score) flags far more than q. Like ROC-AUC it is
computed over recorded sites only.
"""

import numpy as np

def maxent(X_bg, X_pos, seed=0):
    """Fit elapid's MaxEnt on background X_bg and presences X_pos; return a scorer."""
    from elapid import MaxentModel

    X = np.vstack([X_pos, X_bg])
    y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_bg))]
    model = MaxentModel(random_state=seed)
    model.fit(X, y)
    return lambda Z: np.asarray(model.predict(Z), dtype=np.float64).ravel()


def logistic(X_bg, X_pos):
    """Fit logistic regression of presences against background; return a scorer."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.vstack([X_pos, X_bg])
    y = np.r_[np.ones(len(X_pos)), np.zeros(len(X_bg))]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=5000, class_weight="balanced"))
    model.fit(X, y)
    return lambda Z: model.decision_function(Z).astype(np.float64)


def kvamme(scores_pos, scores_pop, q):
    """Flagged area share, captured site share and gain for the top q.

    scores_pop are the scores of the whole scoring population (positives and
    negatives). The q * n highest cells are flagged; the cells tied with the
    last of them are flagged in the fraction that completes q * n. The gain is
    NaN when no site is captured.
    """
    scores_pop = np.asarray(scores_pop)
    scores_pos = np.asarray(scores_pos)
    n = scores_pop.size
    m = q * n
    t = np.partition(scores_pop, n - int(np.ceil(m)))[n - int(np.ceil(m))]
    above, tied = np.sum(scores_pop > t), np.sum(scores_pop == t)
    frac = (m - above) / tied
    area = float((above + frac * tied) / n)
    sites = float((np.sum(scores_pos > t) + frac * np.sum(scores_pos == t))
                  / scores_pos.size)
    gain = 1 - area / sites if sites > 0 else float("nan")
    return area, sites, gain
