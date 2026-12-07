"""Re-runs the paper pipeline (same steps as the notebook) and saves the proposed CatBoost model for the web app."""
import json, warnings
import numpy as np, pandas as pd
from math import gamma
from scipy.stats import skew, f_oneway
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, cohen_kappa_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
warnings.filterwarnings('ignore')

SEED = 42; rng = np.random.default_rng(SEED)
N_ITER_SA, K_FEATURES = 1000, 14
NUM_COLS = ['age','bp','sg','al','su','bgr','bu','sc','sod','pot','hemo','pcv','wbcc','rbcc']
CAT_COLS = ['rbc','pc','pcc','ba','htn','dm','cad','appet','pe','ane']
OUTLIER_COLS = ['age','bp','bgr','bu','sc','sod','pot','hemo','pcv','wbcc','rbcc']

# 1. data + encoding + missing values
raw = pd.read_csv('chronic_kidney_disease.csv').replace('?', np.nan)
raw[NUM_COLS] = raw[NUM_COLS].apply(pd.to_numeric)
df = raw.copy(); cat_map = {}
for c in CAT_COLS:
    ok = df[c].notna(); le = LabelEncoder(); enc = pd.Series(np.nan, index=df.index)
    enc[ok] = le.fit_transform(df.loc[ok, c]); df[c] = enc
    cat_map[c] = {str(k): int(i) for i, k in enumerate(le.classes_)}
y = pd.Series(LabelEncoder().fit_transform(df['class']))           # ckd = 0, notckd = 1
X = df.drop(columns='class')
for c in CAT_COLS: X[c] = X[c].fillna(X[c].mode()[0])
X[NUM_COLS] = KNNImputer(n_neighbors=5).fit_transform(X[NUM_COLS])

# 2. Cuckoo Search outlier adjustment
def levy(size, beta=1.5):
    sigma = (gamma(1+beta)*np.sin(np.pi*beta/2) / (gamma((1+beta)/2)*beta*2**((beta-1)/2)))**(1/beta)
    return rng.normal(0, sigma, size) / np.abs(rng.normal(0, 1, size))**(1/beta)
def fitness_cs(x, lo, hi):
    xc = np.clip(x, lo, hi); s = skew(xc)
    return 1e9 if not np.isfinite(s) else abs(s) + 0.5*np.mean(xc != x)
def cuckoo_search(x, n_nests=15, max_iter=50, pa=0.25):
    q1, q3 = np.percentile(x, [25, 75]); low, high = np.array([x.min(), q3]), np.array([q1, x.max()])
    nests = rng.uniform(low, high, (n_nests, 2)); fit = np.array([fitness_cs(x, *n) for n in nests])
    best, best_fit = nests[fit.argmin()].copy(), fit.min()
    for _ in range(max_iter):
        new = np.clip(nests + 0.1*(high-low)*levy((n_nests, 2))*(nests-best+1e-12), low, high)
        nf = np.array([fitness_cs(x, *n) for n in new]); better = nf < fit; nests[better], fit[better] = new[better], nf[better]
        ab = rng.random(n_nests) < pa; nests[ab] = rng.uniform(low, high, (ab.sum(), 2)); fit[ab] = [fitness_cs(x, *n) for n in nests[ab]]
        if fit.min() < best_fit: best_fit, best = fit.min(), nests[fit.argmin()].copy()
    return best
bounds = {}
for c in OUTLIER_COLS:
    lo, hi = cuckoo_search(X[c].values); bounds[c] = [float(lo), float(hi)]; X[c] = np.clip(X[c].values, lo, hi)

# 3. ANOVA, standardization
pvals = pd.Series({c: f_oneway(X.loc[y==0, c], X.loc[y==1, c]).pvalue for c in X.columns})
X = X.drop(columns=pvals[pvals > 0.05].index.tolist())
scaler = StandardScaler().fit(X); Xs = pd.DataFrame(scaler.transform(X), columns=X.columns)
unscaled = X.copy()

# 4. Simulated Annealing feature selection (subset size fixed to 14, as in the notebook)
Xv, yv = Xs.values, y.values; cv3 = StratifiedKFold(3, shuffle=True, random_state=SEED)
def fitness_sa(mask):
    acc = np.array([RandomForestClassifier(30, random_state=SEED).fit(Xv[a][:, mask], yv[a]).score(Xv[b][:, mask], yv[b])
                    for a, b in cv3.split(Xv, yv)])
    return -acc.mean()
current = np.zeros(Xs.shape[1], dtype=bool); current[rng.choice(Xs.shape[1], K_FEATURES, replace=False)] = True
best, best_score, T = current.copy(), fitness_sa(current), 1.0
for _ in range(N_ITER_SA):
    nb = current.copy(); nb[rng.choice(np.flatnonzero(current))] = False; nb[rng.choice(np.flatnonzero(~current))] = True
    s = fitness_sa(nb)
    if s < best_score or rng.random() < np.exp((best_score - s) / T): current = nb
    if s < best_score: best, best_score = nb.copy(), s
    T *= 0.995
selected = list(Xs.columns[best]); print('Selected features:', selected)
Xs = Xs[selected]

# 5. split, SMOTE, proposed CatBoost (paper Table IX)
X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2, stratify=y, random_state=SEED)
X_tr, y_tr = SMOTE(sampling_strategy={0: 450, 1: 450}, random_state=SEED).fit_resample(X_train, y_train)
model = CatBoostClassifier(border_count=32, depth=8, iterations=200, l2_leaf_reg=3, learning_rate=0.01, verbose=0, random_seed=SEED)
model.fit(np.asarray(X_tr), np.asarray(y_tr))
pred, proba = model.predict(np.asarray(X_test)), model.predict_proba(np.asarray(X_test))[:, 1]
metrics = {'accuracy': accuracy_score(y_test, pred), 'auc': roc_auc_score(y_test, proba),
           'kappa': cohen_kappa_score(y_test, pred), 'confusion_matrix': confusion_matrix(y_test, pred).tolist()}
print(metrics)

# 6. save artifacts
import os; os.makedirs('model_artifacts', exist_ok=True)
model.save_model('model_artifacts/catboost_ckd.cbm')
idx = [list(X.columns).index(f) for f in selected]
meta = {'features': selected,
        'clip_bounds': {f: bounds[f] for f in selected if f in bounds},
        'scaler_mean': {f: float(scaler.mean_[i]) for f, i in zip(selected, idx)},
        'scaler_scale': {f: float(scaler.scale_[i]) for f, i in zip(selected, idx)},
        'cat_map': {f: cat_map[f] for f in selected if f in cat_map},
        'num_ranges': {f: [float(raw[f].min()), float(raw[f].max()), float(raw[f].median())] for f in selected if f in NUM_COLS},
        'discrete_values': {f: sorted(float(v) for v in raw[f].dropna().unique()) for f in ['sg','al','su'] if f in selected},
        'class_names': {'0': 'CKD', '1': 'Not CKD'}, 'metrics': metrics,
        'n_train_after_smote': int(len(y_tr)), 'n_test': int(len(y_test))}
# example patients for the UI: real test rows with no missing value in the selected features
ex = {}
raw_test = raw.loc[X_test.index]
for label, name in ((0, 'Example: CKD patient'), (1, 'Example: Not-CKD person')):
    for i in X_test.index[(y_test == label).values]:
        r = raw_test.loc[i, selected]
        if r.notna().all() and abs(model.predict_proba(np.asarray(X_test.loc[[i]]))[0, 1] - label) < 0.1:
            ex[name] = {f: (float(r[f]) if f in NUM_COLS else str(r[f])) for f in selected}; break
meta['examples'] = ex
json.dump(meta, open('model_artifacts/meta.json', 'w'), indent=1)
X_test.assign(y=y_test).to_csv('model_artifacts/_test_scaled.csv', index=False)   # used only for the consistency check
unscaled.loc[X_test.index, selected].to_csv('model_artifacts/_test_unscaled.csv', index=False)
print('saved')
