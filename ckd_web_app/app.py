import numpy as np, pandas as pd, streamlit as st
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from predictor import load, predict, FEATURE_INFO

st.set_page_config(page_title='CKD Detection', page_icon='🩺', layout='wide')

@st.cache_resource
def get_model():
    return load()
model, meta = get_model()
feats = meta['features']

FRIENDLY = {'normal': 'Normal', 'abnormal': 'Abnormal', 'present': 'Present', 'notpresent': 'Not present',
            'yes': 'Yes', 'no': 'No', 'good': 'Good', 'poor': 'Poor'}

def load_example():
    ex = meta['examples'].get(st.session_state['example'])
    if ex:
        for f, v in ex.items(): st.session_state[f'in_{f}'] = v

st.title('🩺 Chronic Kidney Disease Detection')
st.caption('Fine-tuned CatBoost with Cuckoo Search outlier adjustment, Simulated Annealing feature selection and SHAP explanation.')

st.sidebar.header('Quick start')
st.sidebar.selectbox('Load an example', ['(enter values manually)'] + list(meta['examples']), key='example', on_change=load_example)
st.sidebar.info('Examples are real, correctly classified rows from the held-out test set of the UCI CKD dataset.')

st.subheader('Patient data')
inputs, cols = {}, st.columns(3)
for i, f in enumerate(feats):
    name, unit, step = FEATURE_INFO[f]
    label = f'{name} ({unit})' if unit else name
    with cols[i % 3]:
        if f in meta['cat_map']:
            opts = sorted(meta['cat_map'][f], key=meta['cat_map'][f].get)
            inputs[f] = st.selectbox(label, opts, format_func=lambda v: FRIENDLY.get(v, v), key=f'in_{f}')
        elif f in meta['discrete_values']:
            inputs[f] = st.selectbox(label, meta['discrete_values'][f], format_func=lambda v, f=f: f'{v:.3f}' if f == 'sg' else f'{v:.0f}', key=f'in_{f}')
        else:
            lo, hi, med = meta['num_ranges'][f]
            inputs[f] = st.number_input(label, min_value=0.0, max_value=float(hi * 2), value=float(med), step=step, key=f'in_{f}')

if st.button('Detect', type='primary'):
    r = predict(inputs, model, meta)
    st.divider(); st.subheader('Result')
    c1, c2 = st.columns([1, 1])
    with c1:
        (st.error if r['is_ckd'] else st.success)(
            '**CKD detected**' if r['is_ckd'] else '**No CKD detected**', icon='⚠️' if r['is_ckd'] else '✅')
        m1, m2 = st.columns(2)
        m1.metric('Probability of CKD', f"{r['p_ckd']*100:.1f}%"); m2.metric('Probability of Not CKD', f"{r['p_not_ckd']*100:.1f}%")
        st.progress(r['p_ckd'], text='CKD probability')
    with c2:
        st.markdown('**Why this prediction? (SHAP contribution of each feature)**')
        s = r['contrib'].reindex(r['contrib'].abs().sort_values().index)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.barh([FEATURE_INFO[f][0] for f in s.index], s.values, color=['#d62728' if v > 0 else '#2ca02c' for v in s.values])
        ax.axvline(0, color='grey', lw=.8); ax.set_xlabel('◄ towards Not CKD        towards CKD ►')
        plt.tight_layout(); st.pyplot(fig)

    st.markdown('**Input values**')
    st.dataframe(pd.DataFrame({'Feature': [FEATURE_INFO[f][0] for f in feats],
                               'Entered': [str(inputs[f]) for f in feats],
                               'Value used by model': [f"{r['used'][f]:.3f}" if isinstance(r['used'][f], float) else str(r['used'][f]) for f in feats],
                               'Contribution (log-odds, + = CKD)': [round(float(r['contrib'][f]), 3) for f in feats]}),
                 hide_index=True)

with st.expander('How the model works'):
    m = meta['metrics']; cm = m['confusion_matrix']
    st.markdown(f"""
**Pipeline (paper methodology):** label encoding → KNN / mode imputation → Cuckoo Search outlier adjustment → ANOVA feature significance → standardization → Simulated Annealing feature selection ({len(feats)} features) → 80:20 split → SMOTE (450/450) → CatBoost.

**Selected features:** {', '.join(FEATURE_INFO[f][0] for f in feats)}

**Held-out test set ({meta['n_test']} patients):** accuracy {m['accuracy']*100:.2f}% · AUC {m['auc']:.4f} · Cohen's kappa {m['kappa']:.4f}

Confusion matrix (rows: true CKD / Not CKD, columns: predicted CKD / Not CKD): `{cm}`""")

st.caption('⚠️ Academic project built on the UCI CKD dataset (400 patients). Not a medical device and not a substitute for clinical diagnosis.')
