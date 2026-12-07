import json, numpy as np, pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier, Pool

ART = Path(__file__).resolve().parent / 'model_artifacts'

# display name, unit, step (Table I of the paper / UCI attribute information)
FEATURE_INFO = {
    'age': ('Age', 'years', 1.0), 'bp': ('Blood pressure', 'mm/Hg', 1.0), 'sg': ('Specific gravity (urine)', '', None),
    'al': ('Albumin (urine)', 'grade 0-5', None), 'su': ('Sugar (urine)', 'grade 0-5', None),
    'rbc': ('Red blood cells', '', None), 'pc': ('Pus cells', '', None), 'pcc': ('Pus cell clumps', '', None),
    'ba': ('Bacteria (urine)', '', None), 'bgr': ('Blood glucose random', 'mgs/dl', 1.0), 'bu': ('Blood urea', 'mgs/dl', 1.0),
    'sc': ('Serum creatinine', 'mgs/dl', 0.1), 'sod': ('Sodium', 'mEq/L', 1.0), 'pot': ('Potassium', 'mEq/L', 0.1),
    'hemo': ('Hemoglobin', 'gms', 0.1), 'pcv': ('Packed cell volume', '', 1.0), 'wbcc': ('White blood cell count', 'cells/cumm', 100.0),
    'rbcc': ('Red blood cell count', 'millions/cmm', 0.1), 'htn': ('Hypertension', '', None), 'dm': ('Diabetes mellitus', '', None),
    'cad': ('Coronary artery disease', '', None), 'appet': ('Appetite', '', None), 'pe': ('Pedal edema', '', None), 'ane': ('Anemia', '', None),
}

def load():
    model = CatBoostClassifier()
    model.load_model(str(ART / 'catboost_ckd.cbm'))
    with open(ART / 'meta.json') as f:
        meta = json.load(f)
    return model, meta

def prepare(inputs, meta):
    """raw form values -> (model input row, values used by the model after outlier clipping)"""
    used, row = {}, []
    for f in meta['features']:
        v = inputs[f]
        if f in meta['cat_map']:
            v = meta['cat_map'][f][str(v)]                                   # label encoding
        elif f in meta['clip_bounds']:
            lo, hi = meta['clip_bounds'][f]; v = float(np.clip(v, lo, hi))   # Cuckoo Search bounds
        used[f] = v
        row.append((float(v) - meta['scaler_mean'][f]) / meta['scaler_scale'][f])   # standardization
    return np.array([row]), used

def predict(inputs, model, meta):
    x, used = prepare(inputs, meta)
    p_not_ckd = float(model.predict_proba(x)[0, 1])
    shap = model.get_feature_importance(Pool(x), type='ShapValues')[0][:-1]       # log-odds towards "Not CKD"
    contrib = pd.Series(-shap, index=meta['features'])                            # flipped: positive = towards CKD
    return {'p_ckd': 1 - p_not_ckd, 'p_not_ckd': p_not_ckd, 'is_ckd': p_not_ckd < 0.5, 'contrib': contrib, 'used': used}
