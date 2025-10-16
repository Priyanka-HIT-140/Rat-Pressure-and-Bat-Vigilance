
"""HIT140 Assessment 3 – GroupNN Final Script
Run locally or in Colab (adjust PROJECT_ROOT). Saves outputs to ./figures and ./tables.
"""
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROJECT_ROOT = os.getcwd()
FIG_DIR = os.path.join(PROJECT_ROOT, 'figures')
TAB_DIR = os.path.join(PROJECT_ROOT, 'tables')
DATA_RAW = os.path.join(PROJECT_ROOT, 'data', 'raw')
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(TAB_DIR, exist_ok=True)

# ---- Load ----
d1_path = os.path.join(DATA_RAW, 'dataset1.csv')
d2_path = os.path.join(DATA_RAW, 'dataset2.csv')
d1 = pd.read_excel(d1_path) if d1_path.endswith('.xlsx') else pd.read_csv(d1_path)
d2 = pd.read_excel(d2_path) if d2_path.endswith('.xlsx') else pd.read_csv(d2_path)

# ---- Standardise ----
def standardise_cols(df):
    return df.rename(columns={c: c.strip().lower().replace(' ', '_').replace('/', '_') for c in df.columns})

d1c = standardise_cols(d1.copy())
d2c = standardise_cols(d2.copy())

for col in [c for c in ['start_time','timestamp','time','period_start','rat_period_start'] if c in d1c.columns]:
    d1c[col] = pd.to_datetime(d1c[col], errors='coerce', dayfirst=True)
for col in [c for c in ['start_time','timestamp','time','period_start','rat_period_start'] if c in d2c.columns]:
    d2c[col] = pd.to_datetime(d2c[col], errors='coerce', dayfirst=True)

# ---- Features ----
rat_minutes_col = next((c for c in ['rat_minutes','minutes_of_rat_presence','rat_time_minutes','rat_presence_minutes'] if c in d2c.columns), None)
if rat_minutes_col:
    d2c['rat_pressure'] = pd.to_numeric(d2c[rat_minutes_col], errors='coerce') / 30.0
else:
    arrivals_col = next((c for c in ['rat_arrival_number','rat_arrivals','arrivals'] if c in d2c.columns), None)
    d2c['rat_pressure'] = (pd.to_numeric(d2c[arrivals_col], errors='coerce') / 0.5) if arrivals_col else np.nan

date_col = next((c for c in ['start_time','rat_period_start','period_start','timestamp','date'] if c in d2c.columns), None)
if date_col:
    m = d2c[date_col].dt.month
    def m2s(mm):
        return 'summer' if mm in [12,1,2] else 'autumn' if mm in [3,4,5] else 'winter' if mm in [6,7,8] else 'spring' if mm in [9,10,11] else np.nan
    d2c['season'] = m.map(m2s)
    d2c['season'] = pd.Categorical(d2c['season'], categories=['summer','autumn','winter','spring'], ordered=True)

vigil_col = next((c for c in ['bat_landing_to_food','landing_to_food_seconds','landing_to_feed_delay','time_to_food'] if c in d1c.columns), None)
if vigil_col is None:
    raise ValueError('Cannot find vigilance column in dataset1.')
d1c['vigilance_cont'] = pd.to_numeric(d1c[vigil_col], errors='coerce')
d1c['vigilance_high'] = (d1c['vigilance_cont'] > d1c['vigilance_cont'].median()).astype(int)

t1 = next((c for c in ['start_time','timestamp','time','period_start'] if c in d1c.columns), None)
t2 = next((c for c in ['start_time','rat_period_start','period_start','timestamp'] if c in d2c.columns), None)
if t1 is None or t2 is None:
    raise ValueError('Missing timestamp columns for merge.')
d1c['block'] = d1c[t1].dt.floor('30min'); d2c['block'] = d2c[t2].dt.floor('30min')

d2c_small = d2c[['block','season','rat_pressure']].drop_duplicates()
d = d1c.merge(d2c_small, on='block', how='left')

# ---- EDA ----
sns.set_theme()
plt.figure(); sns.boxplot(data=d2c, x='season', y='rat_pressure'); plt.title('Rat Pressure by Season'); plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR,'F1_rat_pressure_by_season.png'), dpi=300)
plt.figure(); sns.scatterplot(data=d, x='rat_pressure', y='vigilance_cont', hue='season', alpha=0.6); plt.title('Vigilance vs Rat Pressure'); plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR,'F2_vigilance_vs_ratpressure.png'), dpi=300)

# ---- Model A ----
outcome = 'risk' if ('risk' in d.columns and d['risk'].notna().any()) else 'vigilance_high'
dfA = d[[outcome,'rat_pressure','season']].dropna().copy()
res_A = smf.logit(f"{outcome} ~ rat_pressure * C(season)", data=dfA).fit(disp=False)
or_ci = pd.DataFrame({'term': res_A.params.index,'OR': np.exp(res_A.params.values),'CI_low': np.exp(res_A.conf_int()[0].values),'CI_high': np.exp(res_A.conf_int()[1].values),'p': res_A.pvalues.values})
or_ci.to_csv(os.path.join(TAB_DIR,'T_A_odds_ratios.csv'), index=False)

# ---- Model B ----
if 'hours_after_sunset' not in d.columns:
    cand = next((c for c in d.columns if ('hours_after' in c and 'sunset' in c)), None)
    if cand: d = d.rename(columns={cand: 'hours_after_sunset'})
dfB = d[['vigilance_cont','rat_pressure','season','hours_after_sunset']].dropna().copy()
res_B = smf.ols('vigilance_cont ~ rat_pressure * C(season) + hours_after_sunset', data=dfB).fit(cov_type='HC3')
coef_tbl = pd.DataFrame({'term': res_B.params.index,'coef': res_B.params.values,'robust_se': res_B.bse.values,'CI_low': res_B.conf_int()[0].values,'CI_high': res_B.conf_int()[1].values,'p': res_B.pvalues.values})
coef_tbl.to_csv(os.path.join(TAB_DIR,'T_B_coeffs.csv'), index=False)

# ---- VIF & residuals ----
res_B_plain = smf.ols('vigilance_cont ~ rat_pressure * C(season) + hours_after_sunset', data=dfB).fit()
X = res_B_plain.model.exog
vif = pd.DataFrame({'feature': res_B_plain.model.exog_names,'VIF': [variance_inflation_factor(X, i) for i in range(X.shape[1])]}); vif.to_csv(os.path.join(TAB_DIR,'T_VIF.csv'), index=False)
plt.figure(); sns.histplot(res_B.resid, kde=True); plt.title('Residuals (OLS, HC3)'); plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR,'F3_residuals_hist.png'), dpi=300)

# ---- Marginal effects ----
cats = dfB['season'].cat.categories if pd.api.types.is_categorical_dtype(dfB['season']) else sorted(dfB['season'].astype(str).unique().tolist())
rat_min, rat_max = np.nanpercentile(dfB['rat_pressure'], [1,99])
rows = []
for s in cats:
    sub = dfB[dfB['season'].astype(str) == str(s)]
    if sub.empty: continue
    rp = np.linspace(rat_min, rat_max, 60)
    tmp = pd.DataFrame({'rat_pressure': rp,'season': pd.Categorical([s]*len(rp), categories=cats, ordered=True) if pd.api.types.is_categorical_dtype(dfB['season']) else [s]*len(rp),'hours_after_sunset': float(sub['hours_after_sunset'].median())})
    pred = res_B.get_prediction(tmp).summary_frame(alpha=0.05)
    tmp['pred'] = pred['mean'].values; tmp['ci_low'] = pred['mean_ci_lower'].values; tmp['ci_high'] = pred['mean_ci_upper'].values
    rows.append(tmp)
me = pd.concat(rows, ignore_index=True)
plt.figure()
for s in (cats if isinstance(cats, list) else list(cats)):
    g = me[me['season'].astype(str) == str(s)]
    if g.empty: continue
    plt.plot(g['rat_pressure'], g['pred'], label=str(s))
    plt.fill_between(g['rat_pressure'], g['ci_low'], g['ci_high'], alpha=0.15, linewidth=0)
plt.xlabel('Rat pressure'); plt.ylabel('Predicted vigilance (continuous)'); plt.title('Marginal effect of rat pressure by season'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR,'F4_marginal_effects_season.png'), dpi=300)

# ---- Sensitivity P75 ----
dfS = dfB.copy()
th75 = dfS['vigilance_cont'].quantile(0.75)
dfS['vigilance_high_75'] = (dfS['vigilance_cont'] > th75).astype(int)
try:
    res_sens = smf.logit('vigilance_high_75 ~ rat_pressure * C(season)', data=dfS.dropna()).fit(disp=False)
except Exception:
    res_sens = smf.glm('vigilance_high_75 ~ rat_pressure * C(season)', data=dfS.dropna(), family=sm.families.Binomial()).fit()
or75 = pd.DataFrame({'term': res_sens.params.index,'OR': np.exp(res_sens.params.values),'CI_low': np.exp(res_sens.conf_int()[0].values),'CI_high': np.exp(res_sens.conf_int()[1].values),'p': res_sens.pvalues.values})
or75.to_csv(os.path.join(TAB_DIR,'T_SENS_75_odds_ratios.csv'), index=False)

print('Done. Figures in ./figures, tables in ./tables')
