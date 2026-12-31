# STEP 1: mount Google Drive, imports, configuration, seeds, file checks
from google.colab import drive
drive.mount('/content/drive')

import os, json, glob, time, math, random, warnings, pickle, itertools, copy, sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from astropy.io import fits
import joblib
warnings.filterwarnings('ignore')

BASE = '/content/drive/MyDrive/Exoplanet_Project'
PATHS = dict(
    koi_csv      = f'{BASE}/data/cumulative_2026.08.12_06.53.45.csv',
    raw_flux     = f'{BASE}/raw_flux',
    graph        = f'{BASE}/graph',
    models       = f'{BASE}/models',
    sample_frame = f'{BASE}/cleaned_data/sample_frame.csv',
    download_log = f'{BASE}/download_log.csv',
)
REV = f'{BASE}/revision'
for sub in ['data', 'models', 'results', 'figures', 'cache']:
    os.makedirs(f'{REV}/{sub}', exist_ok=True)

# ---------------- configuration (all of this is saved in Step 18) ----------------
CFG = dict(
    SEED = 42,                 # master seed for the split, searches and training
    N_TRIALS = 12,             # identical tuning budget (number of configurations) for EVERY model
    SELECT_METRIC = 'pr_auc',  # validation metric used to choose the final configuration
    THRESHOLD = 0.5,           # probability threshold used for every hard label
    N_BOOT = 5000,             # bootstrap resamples (matches the paper text)
    # light-curve processing
    DETREND_WINDOW = 401,      # running-median window in cadences (about 8.2 d for 29.4 min cadence)
    GAP_DAYS = 0.5,            # a time gap larger than this starts a new segment
    MASK_HALF_WIDTH_DUR = 0.75,# transit mask half-width = 0.75 x duration (mask = 1.5 x duration)
    CLIP_SIGMA = 5.0,          # outlier clip; downward clipping is NEVER applied inside transit masks
    GLOBAL_BINS = 2001, LOCAL_BINS = 201, LOCAL_HALF_WIDTH_DUR = 2.0,
    MIN_GLOBAL_FILLED = 0.5, MIN_LOCAL_FILLED = 0.25,
    PLAUSIBLE_RADIUS_MAX = 25.0,   # Earth radii; about 2.2 Jupiter radii (used only for the M7 analysis)
    SNR_BANDS = [0, 10, 20, 50, 1e9],
    SPLIT_FRACTIONS = (0.70, 0.15, 0.15),
    MAX_EPOCHS = 60, PATIENCE = 10, BATCH = 32,
    N_REPEAT_SPLITS = 10, N_REPEAT_DEEP = 3,
)
SEED = CFG['SEED']

def set_seed(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except Exception:
        pass
set_seed(SEED)

# ---------------- check that the files the notebooks created are really there ----------------
required = {
    'KOI catalogue': PATHS['koi_csv'],
    'raw_flux folder': PATHS['raw_flux'],
    'graph folder': PATHS['graph'],
    'models folder': PATHS['models'],
    'old test split': f"{PATHS['graph']}/test_set.npz",
    'old results table': f"{PATHS['graph']}/final_test_results_all_models.csv",
    'old scaled test features': f"{PATHS['graph']}/X_test_scaled.npy",
    'old test labels': f"{PATHS['graph']}/y_test.npy",
    'old test feature table': f"{PATHS['graph']}/test_feature_table.csv",
    'old RF': f"{PATHS['models']}/random_forest_final.joblib",
    'old XGB': f"{PATHS['models']}/xgboost_final.joblib",
    'old SVM': f"{PATHS['models']}/svm_final.joblib",
    'old Transformer': f"{PATHS['models']}/transformer.pt",
}
missing = [k for k, v in required.items() if not os.path.exists(v)]
for k, v in required.items():
    print(('OK      ' if os.path.exists(v) else 'MISSING ') + k.ljust(26) + v)
if missing:
    print('\nWARNING: missing items:', missing, '\nSteps that need them will tell you. Check the path in the Drive sidebar.')
n_fits = len([f for f in os.listdir(PATHS['raw_flux']) if f.endswith('.fits')]) if os.path.isdir(PATHS['raw_flux']) else 0
print('\nFITS files in raw_flux:', n_fits)

try:
    import torch
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('torch', torch.__version__, '| device:', DEVICE)
except Exception as e:
    print('torch not available:', e)


# STEP 2: reproduce and diagnose the OLD results (fixes the cell 219 problem, tests the old Transformer)
import torch, torch.nn as nn
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, accuracy_score, confusion_matrix)

def metrics(y, p, thr=None):
    thr = CFG['THRESHOLD'] if thr is None else thr
    y = np.asarray(y).astype(int); p = np.asarray(p, float); pred = (p >= thr).astype(int)
    out = dict(
        precision = precision_score(y, pred, zero_division=0),
        recall    = recall_score(y, pred, zero_division=0),
        f1        = f1_score(y, pred, zero_division=0),
        accuracy  = accuracy_score(y, pred),
        pos_rate  = pred.mean(),
    )
    if len(np.unique(y)) == 2:
        out['roc_auc'] = roc_auc_score(y, p); out['pr_auc'] = average_precision_score(y, p)
    else:
        out['roc_auc'] = np.nan; out['pr_auc'] = np.nan
    return out

G_ = PATHS['graph']; M_ = PATHS['models']
tset = np.load(f'{G_}/test_set.npz')
X_old_flux, y_old, id_old = tset['X'], tset['y'].astype(int), tset['kepid']
print('old test set:', X_old_flux.shape, 'positives:', y_old.sum(), 'negatives:', (1 - y_old).sum())

# --- scaled features exactly as saved in the old notebook 2 ---
X_te_scaled = np.load(f'{G_}/X_test_scaled.npy'); y_te_saved = np.load(f'{G_}/y_test.npy').astype(int)
tf = pd.read_csv(f'{G_}/test_feature_table.csv')
# The tabular files (X_test_scaled.npy, y_test.npy, test_feature_table.csv) keep the order of the feature table, which can differ
# from the order of test_set.npz (flux). So every tabular model is scored with y_test.npy and the flux model with test_set.npz labels.
same_order = bool(len(y_te_saved) == len(y_old) and (y_te_saved == y_old).all())
print('tabular row order identical to flux test set order:', same_order)
if not same_order:
    print('orders differ (not an error): tabular models use y_test.npy, the old Transformer uses test_set.npz labels')
print('test positives  tabular:', int(y_te_saved.sum()), '| flux:', int(y_old.sum()))

rf_old  = joblib.load(f'{M_}/random_forest_final.joblib')
xgb_old = joblib.load(f'{M_}/xgboost_final.joblib')
svm_old = joblib.load(f'{M_}/svm_final.joblib')
rows = []
for name, m in [('Random Forest', rf_old), ('XGBoost', xgb_old), ('SVM', svm_old)]:
    rows.append(dict(model=name, input='SCALED (correct, used in training)', **metrics(y_te_saved, m.predict_proba(X_te_scaled)[:, 1])))

# --- demonstrate the cell 219 problem: models fitted on scaled data fed UNSCALED data ---
try:
    cols = [c.strip() for c in open(f'{G_}/feature_columns.txt') if c.strip()]
    Xun = tf[cols].copy()
    for c in cols:
        Xun[c] = Xun[c].fillna(Xun[c].median())
    for name, m in [('Random Forest', rf_old), ('XGBoost', xgb_old)]:
        rows.append(dict(model=name, input='UNSCALED (the bug)', **metrics(y_te_saved, m.predict_proba(Xun.values)[:, 1])))
except Exception as e:
    print('could not build the unscaled demonstration:', e)

# --- old Transformer exactly as defined in the old notebook 3 ---
class OldLightCurveTransformer(nn.Module):
    def __init__(self, seq_len=2001, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, 1)
    def forward(self, x):
        x = self.input_proj(x) + self.pos_embedding
        x = self.encoder(x).mean(dim=1)
        return self.classifier(x).squeeze(-1)

old_t = OldLightCurveTransformer().to(DEVICE)
old_t.load_state_dict(torch.load(f'{M_}/transformer.pt', map_location=DEVICE))
old_t.eval()
with torch.no_grad():
    xt = torch.tensor(X_old_flux, dtype=torch.float32).unsqueeze(-1).to(DEVICE)
    p_old_t = torch.sigmoid(torch.cat([old_t(xt[i:i+32]) for i in range(0, len(xt), 32)])).cpu().numpy()
rows.append(dict(model='Transformer (old)', input='raw flux near 1.0', **metrics(y_old, p_old_t)))
legacy = pd.DataFrame(rows)
print(legacy.round(4).to_string(index=False))

n_params_old = sum(p.numel() for p in old_t.parameters())
print('\nOLD TRANSFORMER DIAGNOSTICS')
print('  total parameters:', n_params_old)
print('  feed-forward width (PyTorch default, never set in the old code):', old_t.encoder.layers[0].linear1.out_features)
print('  score range: %.6f to %.6f | std of scores: %.2e | unique hard labels: %s' % (p_old_t.min(), p_old_t.max(), p_old_t.std(), np.unique((p_old_t >= .5).astype(int))))
print('  flux fed to it: mean %.4f, std %.4f (transit dips are ~0.001, so the input is almost constant)' % (X_old_flux.mean(), X_old_flux.std()))
ytr_old = np.load(f'{G_}/train_set.npz')['y'].astype(int)
w_old = (ytr_old == 0).sum() / (ytr_old == 1).sum()
pi = ytr_old.mean(); pstar = w_old * pi / (w_old * pi + 1 - pi)
const_loss_old = -(w_old * pi * np.log(pstar) + (1 - pi) * np.log(1 - pstar))
print('  positive-class weight used: %.4f | loss of the best CONSTANT predictor: %.4f (the old training loss plateaued at ~0.625)' % (w_old, const_loss_old))

# --- compare with the numbers in your paper ---
paper = pd.read_csv(f'{G_}/final_test_results_all_models.csv')
print('\nTable in Drive (final_test_results_all_models.csv):'); print(paper.round(4).to_string(index=False))
legacy.to_csv(f'{REV}/results/step2_legacy_reproduction.csv', index=False)


# STEP 3: rebuild the dataset per KOI from the cumulative KOI table, with a full selection funnel
koi = pd.read_csv(PATHS['koi_csv'], comment='#')
print('catalogue rows:', len(koi), '| columns:', len(koi.columns))
need = ['kepid', 'kepoi_name', 'koi_disposition', 'koi_period', 'koi_time0bk', 'koi_duration']
for c in need:
    assert c in koi.columns, f'column {c} not in the KOI table'
for c in ['koi_depth', 'koi_prad', 'koi_model_snr', 'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']:
    if c not in koi.columns:
        print('note: column missing in table, filled with NaN:', c); koi[c] = np.nan

fits_ids = {int(f.split('.')[0]) for f in os.listdir(PATHS['raw_flux']) if f.endswith('.fits') and f.split('.')[0].isdigit()}
print('stars with a downloaded FITS file:', len(fits_ids))

funnel = []
def _f(label, n_koi, n_star=None):
    funnel.append(dict(stage=label, n_kois=int(n_koi), n_stars=int(n_star) if n_star is not None else np.nan))
_f('All rows in cumulative KOI table', len(koi), koi.kepid.nunique())
print('\nDisposition column used as the label source: koi_disposition')
print(koi.koi_disposition.value_counts(dropna=False).to_string())

lab = koi[koi.koi_disposition.isin(['CONFIRMED', 'FALSE POSITIVE'])].copy()
_f('CONFIRMED or FALSE POSITIVE (CANDIDATE excluded: no ground-truth label)', len(lab), lab.kepid.nunique())
lab = lab[lab.koi_period.notna() & lab.koi_time0bk.notna() & lab.koi_duration.notna() & (lab.koi_period > 0) & (lab.koi_duration > 0)].copy()
_f('Complete ephemeris (period, epoch, duration)', len(lab), lab.kepid.nunique())
lab['has_fits'] = lab.kepid.isin(fits_ids)
_f('Star has a downloaded Kepler FITS light curve', lab.has_fits.sum(), lab[lab.has_fits].kepid.nunique())
lab['label'] = (lab.koi_disposition == 'CONFIRMED').astype(int)

# all KOIs of each star are needed to mask their transits, including CANDIDATE ones
koi['dur_d'] = koi.koi_duration / 24.0
lab['dur_d'] = lab.koi_duration / 24.0
ELIG = lab[lab.has_fits].reset_index(drop=True)
print('\nEligible KOIs (before light-curve quality checks):', len(ELIG), 'on', ELIG.kepid.nunique(), 'stars')
print('Class counts (1 = CONFIRMED, 0 = FALSE POSITIVE):', ELIG.label.value_counts().to_dict())
print('Stars with more than one eligible KOI:', int((ELIG.groupby('kepid').size() > 1).sum()))

# compare against the old sample_frame so the change in the sample is on record
if os.path.exists(PATHS['sample_frame']):
    sf = pd.read_csv(PATHS['sample_frame'])
    print('\nold sample_frame rows:', len(sf), '| old stars:', sf.kepid.nunique(), '| overlap with new eligible stars:', len(set(sf.kepid) & set(ELIG.kepid)))
pd.DataFrame(funnel).to_csv(f'{REV}/data/step3_selection_funnel.csv', index=False)
print(pd.DataFrame(funnel).to_string(index=False))


# STEP 4: light-curve processing functions (everything in the paper's Methods is defined here)
# Flux: PDCSAP flux (lightkurve default of the original download), each quarter normalised by its median,
#       default quality mask, long cadence (29.4 min), all available quarters stitched into one file per star.
#       (Read the FITS header of one file in the check at the bottom of this cell to confirm for your own copy.)
# Detrending: running median of CFG['DETREND_WINDOW'] cadences on each continuous segment, with the transits of
#       ALL KOIs on that star masked, so transit dips cannot pull the trend down.
# Folding: phase = ((t - t0 + 0.5P) mod P) - 0.5P, t0 = koi_time0bk (BKJD), P = koi_period.
# Views: global = 2001 median bins over phase -0.5..0.5 ; local = 201 median bins over +/- 2 transit durations.

def load_star(kepid):
    """Return time (BKJD, days) and flux (per-quarter median normalised) for one star, NaNs removed, sorted."""
    with fits.open(f"{PATHS['raw_flux']}/{kepid}.fits") as h:
        d = None
        for ext in h[1:]:
            if ext.data is not None and hasattr(ext.data, 'columns') and 'TIME' in [c.upper() for c in ext.columns.names]:
                d = ext.data; break
        if d is None:
            raise ValueError('no table with a TIME column')
        names = {c.upper(): c for c in d.columns.names}
        t = np.array(d[names['TIME']], dtype=float)
        fcol = names.get('FLUX') or names.get('PDCSAP_FLUX')
        f = np.array(d[fcol], dtype=float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    o = np.argsort(t)
    t, f = t[o], f[o]
    med = np.nanmedian(f)
    return t, f / med

def fold_time(t, t0, P):
    return ((t - t0 + 0.5 * P) % P) - 0.5 * P

def in_transit_mask(t, kois_df, half_width_dur=None):
    hw = CFG['MASK_HALF_WIDTH_DUR'] if half_width_dur is None else half_width_dur
    m = np.zeros(len(t), bool)
    for _, r in kois_df.iterrows():
        if not (np.isfinite(r.koi_period) and np.isfinite(r.koi_time0bk) and np.isfinite(r.dur_d)):
            continue
        m |= np.abs(fold_time(t, r.koi_time0bk, r.koi_period)) < hw * r.dur_d
    return m

def segment_ids(t, gap=None):
    gap = CFG['GAP_DAYS'] if gap is None else gap
    return np.concatenate([[0], np.cumsum(np.diff(t) > gap)])

def running_median_trend(t, f, mask, window=None):
    """Running median of the out-of-transit flux, evaluated at every point, per continuous segment."""
    window = CFG['DETREND_WINDOW'] if window is None else window
    trend = np.full(len(f), np.nan)
    seg = segment_ids(t)
    for s in np.unique(seg):
        idx = np.where(seg == s)[0]
        fs = pd.Series(np.where(mask[idx], np.nan, f[idx]))
        w = int(min(window, max(11, len(idx) // 2 * 2 - 1)))
        tr = fs.rolling(w, center=True, min_periods=max(5, w // 8)).median().values
        good = np.isfinite(tr)
        if good.sum() == 0:
            tr = np.full(len(idx), np.nanmedian(f[idx]))
        else:
            tr = np.interp(t[idx], t[idx][good], tr[good])
        trend[idx] = tr
    return trend

def flatten_star(t, f, kois_df):
    """Detrend with transits masked, then clip outliers (upward everywhere, downward only outside transits)."""
    mask = in_transit_mask(t, kois_df)
    trend = running_median_trend(t, f, mask)
    ff = f / trend
    ok = np.isfinite(ff)
    t, ff, mask = t[ok], ff[ok], mask[ok]
    med = np.median(ff[~mask]) if (~mask).sum() > 20 else np.median(ff)
    sig = 1.4826 * np.median(np.abs(ff[~mask] - med)) if (~mask).sum() > 20 else 1.4826 * np.median(np.abs(ff - med))
    sig = max(sig, 1e-8)
    up = ff > med + CFG['CLIP_SIGMA'] * sig
    down = (ff < med - CFG['CLIP_SIGMA'] * sig) & (~mask)
    keep = ~(up | down)
    return t[keep], ff[keep], mask[keep]

def median_bins(x, y, edges):
    """True median in each bin; NaN for empty bins."""
    nb = len(edges) - 1
    b = np.digitize(x, edges) - 1
    ok = (b >= 0) & (b < nb) & np.isfinite(y)
    out = np.full(nb, np.nan)
    if ok.sum() == 0:
        return out, np.zeros(nb, int)
    df = pd.DataFrame({'b': b[ok], 'y': y[ok]})
    g = df.groupby('b').y
    med, cnt = g.median(), g.size()
    out[med.index.values] = med.values
    c = np.zeros(nb, int); c[cnt.index.values] = cnt.values
    return out, c

def fill_empty(v):
    """Linear interpolation across empty bins (edges held constant). Returns filled vector and filled fraction."""
    m = np.isfinite(v)
    if m.sum() == 0:
        return v, 0.0
    x = np.arange(len(v))
    return np.interp(x, x[m], v[m]), m.mean()

def make_views(t, ff, row, other_mask=None):
    """Global and local views for one KOI. other_mask removes the transits of the star's other KOIs."""
    P, t0, dur = row.koi_period, row.koi_time0bk, row.dur_d
    ph = fold_time(t, t0, P)
    keep = np.ones(len(t), bool) if other_mask is None else ~other_mask
    gedges = np.linspace(-0.5 * P, 0.5 * P, CFG['GLOBAL_BINS'] + 1)
    gv, _ = median_bins(ph[keep], ff[keep], gedges)
    gv, gfill = fill_empty(gv)
    hw = CFG['LOCAL_HALF_WIDTH_DUR'] * dur
    ledges = np.linspace(-hw, hw, CFG['LOCAL_BINS'] + 1)
    lv, _ = median_bins(ph[keep], ff[keep], ledges)
    lv, lfill = fill_empty(lv)
    return gv, lv, gfill, lfill

def lc_features(t, ff, row, other_mask=None):
    """odd_even_ratio, secondary_depth, snr_computed. None of them uses the catalogue depth."""
    P, t0, dur = row.koi_period, row.koi_time0bk, row.dur_d
    keep = np.ones(len(t), bool) if other_mask is None else ~other_mask
    t, ff = t[keep], ff[keep]
    dt = fold_time(t, t0, P)
    ph = dt / P
    out = dict(odd_even_ratio=np.nan, secondary_depth=np.nan, snr_computed=np.nan, n_transits=0)
    # secondary: median baseline (away from both primary and secondary) minus median flux near phase 0.5
    base = np.median(ff[(np.abs(ph) > 0.10) & ((0.5 - np.abs(ph)) > 0.10)]) if ((np.abs(ph) > 0.10) & ((0.5 - np.abs(ph)) > 0.10)).sum() > 20 else np.nan
    sec = ff[(0.5 - np.abs(ph)) < 0.05]
    if np.isfinite(base) and len(sec) >= 5 and dur / P < 0.05:
        out['secondary_depth'] = base - np.median(sec)
    # local baseline and central depth
    absdt = np.abs(dt)
    wb = (absdt > 1.0 * dur) & (absdt <= 3.0 * dur)
    wc = absdt < 0.25 * dur
    if wb.sum() >= 10 and wc.sum() >= 3:
        b = np.median(ff[wb])
        depth_c = b - np.median(ff[wc])
        noise = 1.4826 * np.median(np.abs(ff[wb] - b))
        if noise > 0:
            out['snr_computed'] = depth_c / (noise / np.sqrt(wc.sum()))
    # odd / even transit depths, window = +/- 0.5 duration around each transit, local baseline per transit
    n = np.round((t - t0) / P).astype(int)
    depths = {0: [], 1: []}
    for k in np.unique(n[absdt < 0.5 * dur]):
        sel = n == k
        wi = sel & (absdt < 0.5 * dur)
        wb_k = sel & (absdt > 1.0 * dur) & (absdt <= 3.0 * dur)
        if wi.sum() >= 3 and wb_k.sum() >= 5:
            depths[int(k) % 2].append(np.median(ff[wb_k]) - np.median(ff[wi]))
    out['n_transits'] = len(depths[0]) + len(depths[1])
    if len(depths[0]) >= 1 and len(depths[1]) >= 1:
        ev = np.median(depths[0]); od = np.median(depths[1])
        if abs(ev) > 1e-7:
            out['odd_even_ratio'] = od / ev
    return out

def process_star(kepid, star_kois):
    """Process every eligible KOI of one star. Returns a list of result dicts (one per KOI)."""
    res = []
    all_k = koi[koi.kepid == kepid]
    try:
        t, f = load_star(kepid)
        t, ff, in_mask = flatten_star(t, f, all_k)
    except Exception as e:
        return [dict(kepoi_name=r.kepoi_name, status='fail_read_or_detrend: ' + str(e)[:60]) for _, r in star_kois.iterrows()]
    for _, r in star_kois.iterrows():
        d = dict(kepoi_name=r.kepoi_name)
        if len(t) < 500:
            d['status'] = 'fail_too_few_points'; res.append(d); continue
        if (t.max() - t.min()) < 2 * r.koi_period:
            d['status'] = 'fail_baseline_shorter_than_two_periods'; res.append(d); continue
        others = all_k[all_k.kepoi_name != r.kepoi_name]
        om = in_transit_mask(t, others) & ~in_transit_mask(t, pd.DataFrame([r]))
        gv, lv, gf, lf = make_views(t, ff, r, om)
        d.update(gfill=gf, lfill=lf, n_points=len(t))
        if gf < CFG['MIN_GLOBAL_FILLED']:
            d['status'] = 'fail_global_view_sparse'
        elif lf < CFG['MIN_LOCAL_FILLED']:
            d['status'] = 'fail_local_view_sparse'
        else:
            d['status'] = 'ok'; d['G'] = gv.astype(np.float32); d['L'] = lv.astype(np.float32)
            d.update(lc_features(t, ff, r, om))
        res.append(d)
    return res

# quick check of the first FITS file so you can confirm the flux column and cadence of YOUR files
_first = sorted(fits_ids)[0]
with fits.open(f"{PATHS['raw_flux']}/{_first}.fits") as h:
    print('FITS check for KIC', _first)
    print('  extensions:', [x.name for x in h])
    for ext in h[1:]:
        if ext.data is not None and hasattr(ext.data, 'columns'):
            print('  columns:', ext.columns.names); break
_t, _f = load_star(_first)
print('  points: %d | time span: %.1f d | median cadence: %.2f min | flux median %.4f' % (len(_t), _t.max() - _t.min(), np.median(np.diff(_t)) * 1440, np.median(_f)))


# STEP 5: process every eligible KOI (cached; safe to re-run after a disconnect)
CACHE_PROC = f'{REV}/cache/processed_kois.joblib'
if os.path.exists(CACHE_PROC):
    PROC = joblib.load(CACHE_PROC)
    print('loaded cache with', len(PROC), 'KOI results')
else:
    PROC = {}
stars = sorted(ELIG.kepid.unique())
t_start = time.time()
for i, kid in enumerate(stars):
    sk = ELIG[ELIG.kepid == kid]
    if all(n in PROC for n in sk.kepoi_name):
        continue
    for d in process_star(kid, sk):
        PROC[d['kepoi_name']] = d
    if (i + 1) % 100 == 0:
        print(f'  {i+1}/{len(stars)} stars | {time.time()-t_start:.0f}s')
    if (i + 1) % 300 == 0:
        joblib.dump(PROC, CACHE_PROC)
joblib.dump(PROC, CACHE_PROC)

status = pd.Series({k: v['status'] for k, v in PROC.items()})
print('\nprocessing status over eligible KOIs:'); print(status.value_counts().to_string())

ok_names = [n for n in ELIG.kepoi_name if PROC.get(n, {}).get('status') == 'ok']
META = ELIG[ELIG.kepoi_name.isin(ok_names)].reset_index(drop=True).copy()
G = np.stack([PROC[n]['G'] for n in META.kepoi_name]).astype(np.float32)
L = np.stack([PROC[n]['L'] for n in META.kepoi_name]).astype(np.float32)
for c in ['odd_even_ratio', 'secondary_depth', 'snr_computed', 'n_transits', 'gfill', 'lfill']:
    META[c] = [PROC[n].get(c, np.nan) for n in META.kepoi_name]
META['status'] = 'ok'
print('\nFINAL SAMPLE: %d KOIs on %d stars | CONFIRMED %d | FALSE POSITIVE %d' % (len(META), META.kepid.nunique(), META.label.sum(), (1 - META.label).sum()))
print('G', G.shape, 'L', L.shape, '| NaN in views:', int(np.isnan(G).sum()), int(np.isnan(L).sum()))

TAB_COLS = ['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_model_snr', 'odd_even_ratio', 'secondary_depth', 'snr_computed']
CAT_COLS = ['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_model_snr']
LC_COLS  = ['odd_even_ratio', 'secondary_depth', 'snr_computed']

# archive: the dataset and the KOI-to-star mapping table
elig_status = ELIG[['kepoi_name', 'kepid', 'koi_disposition', 'label']].copy()
elig_status['status'] = [PROC.get(n, {}).get('status', 'not_processed') for n in elig_status.kepoi_name]
elig_status.to_csv(f'{REV}/data/step5_processing_status_all_eligible_kois.csv', index=False)
META.to_csv(f'{REV}/data/step5_final_sample_metadata.csv', index=False)
np.savez_compressed(f'{REV}/data/step5_views.npz', G=G, L=L, kepoi_name=META.kepoi_name.values, kepid=META.kepid.values, label=META.label.values)
print('saved to', f'{REV}/data')


# STEP 6: sample-selection flowchart and comparison of included vs excluded KOIs
fun = pd.read_csv(f'{REV}/data/step3_selection_funnel.csv')
stages = list(fun.stage) + ['Light curve passes quality checks (final sample)']
counts = list(fun.n_kois) + [len(META)]
fig, ax = plt.subplots(figsize=(7.5, 6.4)); ax.axis('off')
n = len(stages)
for i, (s, c) in enumerate(zip(stages, counts)):
    y = 1 - (i + 0.5) / n
    ax.text(0.5, y, f'{s}\nn = {c}', ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', fc='#e8eef7', ec='k'), transform=ax.transAxes)
    if i < n - 1:
        ax.annotate('', xy=(0.5, y - 0.5 / n + 0.045), xytext=(0.5, y - 0.045), xycoords='axes fraction', arrowprops=dict(arrowstyle='->'))
plt.tight_layout(); plt.savefig(f'{REV}/figures/step6_sample_selection_flowchart.png', dpi=200); plt.show()

# included vs excluded among CONFIRMED / FALSE POSITIVE KOIs that have a complete ephemeris
pool = lab.copy()
pool['included'] = pool.kepoi_name.isin(META.kepoi_name)
rows = []
for c in ['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_model_snr']:
    a, b = pool.loc[pool.included, c].dropna(), pool.loc[~pool.included, c].dropna()
    ks = stats.ks_2samp(a, b) if len(a) > 5 and len(b) > 5 else None
    rows.append(dict(feature=c, included_n=len(a), excluded_n=len(b), included_median=a.median(), excluded_median=b.median(),
                     ks_stat=ks.statistic if ks else np.nan, ks_p=ks.pvalue if ks else np.nan))
cmp_tab = pd.DataFrame(rows)
print(cmp_tab.round(4).to_string(index=False))
print('\nconfirmed fraction  included: %.3f | excluded: %.3f' % (pool[pool.included].label.mean(), pool[~pool.included].label.mean()))
print('included:', pool.included.sum(), '| excluded:', (~pool.included).sum())
cmp_tab.to_csv(f'{REV}/results/step6_included_vs_excluded.csv', index=False)
pool.groupby(['included', 'koi_disposition']).size().to_csv(f'{REV}/results/step6_included_vs_excluded_counts.csv')


# STEP 7: fold validation figures, binned example with (a)/(b) labels, feature plot on log scales
rng = np.random.RandomState(SEED)
pick = rng.choice(len(META), 12, replace=False)
fig, axes = plt.subplots(4, 6, figsize=(18, 9))
for k, i in enumerate(pick):
    r = META.iloc[i]
    a1, a2 = axes[k // 3][(k % 3) * 2], axes[k // 3][(k % 3) * 2 + 1]
    a1.plot(np.linspace(-0.5, 0.5, G.shape[1]), G[i], lw=0.6); a1.set_title(f'{r.kepoi_name} global ({r.koi_disposition[:4]})', fontsize=8)
    a2.plot(np.linspace(-2, 2, L.shape[1]), L[i], lw=0.8, color='C1'); a2.set_title('local, x = durations', fontsize=8)
plt.tight_layout(); plt.savefig(f'{REV}/figures/step7_fold_validation_12_random_kois.png', dpi=150); plt.show()

# automatic validation: is the transit really at phase 0 and does its depth track the catalogue?
cen = L[:, L.shape[1] // 2 - 5: L.shape[1] // 2 + 6]
edge = np.concatenate([L[:, :40], L[:, -40:]], axis=1)
depth_meas = np.median(edge, axis=1) - np.median(cen, axis=1)
ok = META.koi_depth.notna().values & (depth_meas > -1)
rho = stats.spearmanr(depth_meas[ok], META.koi_depth.values[ok])
print('Spearman(measured central depth, catalogue koi_depth): rho = %.3f (p = %.2e)' % (rho.statistic, rho.pvalue))
conf = META.label.values == 1
print('CONFIRMED: median measured central depth %.5f; positive in %.1f%% of curves' % (np.median(depth_meas[conf]), 100 * (depth_meas[conf] > 0).mean()))
print('FALSE POS: median measured central depth %.5f; positive in %.1f%% of curves' % (np.median(depth_meas[~conf]), 100 * (depth_meas[~conf] > 0).mean()))
argmin_pos = np.argmin(pd.DataFrame(L).rolling(5, axis=1, center=True, min_periods=1).median().values, axis=1)
near = np.abs(argmin_pos - L.shape[1] // 2) < 0.25 * L.shape[1] / 4
print('fraction of CONFIRMED curves whose local minimum is within +/-0.25 durations of the centre: %.3f' % near[conf].mean())
if rho.statistic < 0.6:
    print('WARNING: correlation is weak. Inspect the figure above before training anything.')

# one confirmed and one false-positive example showing raw folded points and the binned medians, panels labelled (a), (b)
ex = {}
for lab_v in (1, 0):
    cand = META[(META.label == lab_v)].sort_values('koi_model_snr', ascending=False)
    ex[lab_v] = cand.iloc[min(20, len(cand) - 1)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (lab_v, tag) in zip(axes, [(1, '(a)'), (0, '(b)')]):
    r = ex[lab_v]
    t, f = load_star(int(r.kepid)); allk = koi[koi.kepid == r.kepid]
    t, ff, _ = flatten_star(t, f, allk)
    ph = fold_time(t, r.koi_time0bk, r.koi_period) / r.dur_d
    sel = np.abs(ph) < 2
    ax.plot(ph[sel], ff[sel], '.', ms=2, color='0.65', label='folded points')
    i = META.index[META.kepoi_name == r.kepoi_name][0]
    ax.plot(np.linspace(-2, 2, L.shape[1]), L[i], color='C3', lw=1.5, label='201-bin median')
    ax.set_xlabel('Time from mid-transit (transit durations)'); ax.set_ylabel('Normalized flux')
    ax.set_title(f"{tag} {r.kepoi_name}, {r.koi_disposition.title()}", fontsize=10); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{REV}/figures/step7_binning_example.png', dpi=300); plt.show()

# tabular features on log axes (the radius outlier is visible instead of squashing everything else)
fig, axes = plt.subplots(2, 4, figsize=(16, 7)); axes = axes.ravel()
for ax, c in zip(axes, TAB_COLS):
    v = META[c].dropna().values
    pos = v[v > 0]
    if len(pos) > 0 and (c not in ['odd_even_ratio', 'secondary_depth']):
        bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 40)
        ax.hist(pos[META.loc[META[c].notna() & (META[c] > 0), 'label'].values == 1], bins=bins, alpha=.6, label='confirmed')
        ax.hist(pos[META.loc[META[c].notna() & (META[c] > 0), 'label'].values == 0], bins=bins, alpha=.6, label='false positive')
        ax.set_xscale('log')
    else:
        ax.hist(v, bins=40)
    ax.set_title(c, fontsize=10)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{REV}/figures/step7_feature_distributions_log.png', dpi=200); plt.show()
print('largest koi_prad values (Earth radii):', np.sort(META.koi_prad.dropna().values)[-5:].round(1))


# STEP 8: star-grouped train / validation / test split (all KOIs of a star are always in the same split)
from sklearn.model_selection import train_test_split

def split_stars(seed, meta=None, fractions=None):
    meta = META if meta is None else meta
    fr = CFG['SPLIT_FRACTIONS'] if fractions is None else fractions
    st = meta.groupby('kepid').label.max().reset_index()   # star is "positive" if it hosts a confirmed KOI
    tr, rest = train_test_split(st, test_size=fr[1] + fr[2], random_state=seed, stratify=st.label)
    va, te = train_test_split(rest, test_size=fr[2] / (fr[1] + fr[2]), random_state=seed, stratify=rest.label)
    sp = pd.Series('train', index=meta.index)
    sp[meta.kepid.isin(va.kepid)] = 'val'
    sp[meta.kepid.isin(te.kepid)] = 'test'
    return sp.values

META['split'] = split_stars(SEED)
IDX = {s: np.where(META.split.values == s)[0] for s in ['train', 'val', 'test']}
Y = META.label.values.astype(int)
S = {s: set(META.kepid.values[IDX[s]]) for s in IDX}
assert not (S['train'] & S['val']) and not (S['train'] & S['test']) and not (S['val'] & S['test']), 'a star appears in two splits'
print('no star appears in more than one split')
tab = META.groupby(['split', 'label']).size().unstack(fill_value=0).rename(columns={0: 'false_positive', 1: 'confirmed'})
tab['total_kois'] = tab.sum(axis=1); tab['stars'] = META.groupby('split').kepid.nunique()
tab['confirmed_fraction'] = (tab.confirmed / tab.total_kois).round(3)
print(tab.loc[['train', 'val', 'test']].to_string())
tab.to_csv(f'{REV}/results/step8_split_class_counts.csv')
META[['kepoi_name', 'kepid', 'koi_disposition', 'label', 'split']].to_csv(f'{REV}/data/koi_to_split_mapping.csv', index=False)
print('saved koi_to_split_mapping.csv (archive this with the paper)')


# STEP 9: preprocessing fitted on the training set only (missing values, extreme values, scaling, view normalisation)
class TabPrep:
    """median imputation + missingness indicators + winsorisation (0.5 / 99.5 train percentiles) + standardisation."""
    def __init__(self, cols, winsor=(0.5, 99.5), indicators=True):
        self.cols, self.winsor, self.indicators = list(cols), winsor, indicators
    def fit(self, df):
        X = df[self.cols].astype(float).values
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        self.ind_cols = [i for i in range(X.shape[1]) if np.isnan(X[:, i]).any()] if self.indicators else []
        Xi = np.where(np.isnan(X), self.med, X)
        self.lo = np.percentile(Xi, self.winsor[0], axis=0); self.hi = np.percentile(Xi, self.winsor[1], axis=0)
        Xc = np.clip(Xi, self.lo, self.hi)
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-9
        return self
    def transform(self, df):
        X = df[self.cols].astype(float).values
        nan = np.isnan(X)
        Xi = np.where(nan, self.med, X)
        Xc = np.clip(Xi, self.lo, self.hi)
        Z = (Xc - self.mu) / self.sd
        if self.ind_cols:
            Z = np.concatenate([Z, nan[:, self.ind_cols].astype(float)], axis=1)
        return Z.astype(np.float32)

class ViewNorm:
    """per-curve median removed, pooled robust scale (1.4826 x MAD) from the training curves, then arcsinh."""
    def fit(self, V):
        c = V - np.median(V, axis=1, keepdims=True)
        self.scale = 1.4826 * np.median(np.abs(c)) + 1e-12
        return self
    def transform(self, V):
        c = V - np.median(V, axis=1, keepdims=True)
        return np.arcsinh(c / self.scale).astype(np.float32)

def prepare_inputs(meta, G_, L_, tr_idx, cols=TAB_COLS, winsor=(0.5, 99.5)):
    """returns dict with tabular matrix T, normalised views Gn, Ln, and the fitted objects (all fit on tr_idx only)."""
    tp = TabPrep(cols, winsor).fit(meta.iloc[tr_idx])
    gn = ViewNorm().fit(G_[tr_idx]); ln = ViewNorm().fit(L_[tr_idx])
    return dict(T=tp.transform(meta), Gn=gn.transform(G_), Ln=ln.transform(L_), tp=tp, gn=gn, ln=ln)

def flux_features(Gn, Ln):
    """features for classical models: global view mean-pooled 2000 -> 400 values, plus the 201 local values (601 in total)."""
    g = Gn[:, :2000].reshape(len(Gn), 400, 5).mean(axis=2)
    return np.concatenate([g, Ln], axis=1).astype(np.float32)

PREP = prepare_inputs(META, G, L, IDX['train'])
T_all, Gn, Ln = PREP['T'], PREP['Gn'], PREP['Ln']
FF = flux_features(Gn, Ln)
print('tabular matrix', T_all.shape, '(includes missingness indicators:', T_all.shape[1] - len(TAB_COLS), 'columns)')
print('flux feature matrix', FF.shape, '| view scales  global %.3e  local %.3e' % (PREP['gn'].scale, PREP['ln'].scale))
print('normalised view std (train): global %.3f local %.3f' % (Gn[IDX['train']].std(), Ln[IDX['train']].std()))

# missing values and extreme values per split
mt = (META.groupby('split')[TAB_COLS].apply(lambda d: d.isna().sum())).loc[['train', 'val', 'test']]
mt.loc['all'] = mt.sum()
print('\nMissing values per feature and split:'); print(mt.to_string())
mt.to_csv(f'{REV}/results/step9_missing_values.csv')
print('\nKOIs with koi_prad >', CFG['PLAUSIBLE_RADIUS_MAX'], 'Earth radii:', int((META.koi_prad > CFG['PLAUSIBLE_RADIUS_MAX']).sum()),
      '| largest:', float(META.koi_prad.max()))
print('Decision: the same TabPrep object (median imputation, missingness indicators, winsorising at the training 0.5/99.5 percentiles, standardising) feeds every tabular model.')
# the raw flattened views (no centring or scaling) are kept only for the "legacy input" ablation in Step 14


# STEP 10: classical models with an EQUAL tuning budget (CFG['N_TRIALS'] random configurations each, chosen on validation PR-AUC)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import ParameterSampler
from scipy.stats import loguniform, randint, uniform
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception as e:
    HAVE_XGB = False; print('xgboost missing:', e)

N_TR, N_NEG, N_POS = len(IDX['train']), int((Y[IDX['train']] == 0).sum()), int((Y[IDX['train']] == 1).sum())
SPACES = {
    'Random Forest': dict(n_estimators=[100, 200, 400, 600], max_depth=[None, 6, 10, 20], min_samples_leaf=[1, 2, 5], max_features=['sqrt', 'log2', 0.5]),
    'XGBoost': dict(n_estimators=[100, 200, 400, 600], learning_rate=loguniform(0.02, 0.3), max_depth=randint(2, 7),
                    subsample=uniform(0.6, 0.4), colsample_bytree=uniform(0.5, 0.5), min_child_weight=randint(1, 6)),
    'SVM': dict(C=loguniform(0.1, 100), gamma=loguniform(1e-4, 1.0)),
}
def make_classical(name, p, seed=SEED, n_neg=None, n_pos=None):
    n_neg = N_NEG if n_neg is None else n_neg; n_pos = N_POS if n_pos is None else n_pos
    if name == 'Random Forest':
        return RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=-1, **p)
    if name == 'XGBoost':
        return XGBClassifier(scale_pos_weight=n_neg / max(n_pos, 1), random_state=seed, eval_metric='logloss', n_jobs=-1, tree_method='hist', **p)
    if name == 'SVM':
        return SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=seed, **p)

def tune_classical(name, Xtr, ytr, Xva, yva, tag, n_trials=None, seed=SEED):
    n_trials = CFG['N_TRIALS'] if n_trials is None else n_trials
    n_neg, n_pos = int((ytr == 0).sum()), int((ytr == 1).sum())
    trials = []; best = None
    for i, p in enumerate(ParameterSampler(SPACES[name], n_iter=n_trials, random_state=seed)):
        p = {k: (v.item() if hasattr(v, 'item') else v) for k, v in p.items()}
        t0 = time.time()
        m = make_classical(name, p, seed, n_neg, n_pos).fit(Xtr, ytr)
        pv = m.predict_proba(Xva)[:, 1]
        mt = metrics(yva, pv)
        trials.append(dict(model=name, input=tag, trial=i, seconds=round(time.time() - t0, 1), params=json.dumps(p), **{f'val_{k}': v for k, v in mt.items()}))
        if best is None or mt[CFG['SELECT_METRIC']] > best[0]:
            best = (mt[CFG['SELECT_METRIC']], p, m)
    return best[2], best[1], pd.DataFrame(trials)

CLASSICAL = {}; TRIAL_TABLES = []
tr, va = IDX['train'], IDX['val']
for tag, X in [('tabular', T_all), ('flux', FF)]:
    for name in ['Random Forest', 'XGBoost', 'SVM']:
        if name == 'XGBoost' and not HAVE_XGB:
            continue
        m, p, tt = tune_classical(name, X[tr], Y[tr], X[va], Y[va], tag)
        CLASSICAL[(name, tag)] = dict(model=m, params=p)
        TRIAL_TABLES.append(tt)
        _sm = 'val_' + CFG['SELECT_METRIC']
        print('%-14s on %-8s | best %s = %.4f | %s' % (name, tag, _sm, tt[_sm].max(), p))
pd.concat(TRIAL_TABLES).to_csv(f'{REV}/results/step10_classical_trials.csv', index=False)
joblib.dump({k: v['params'] for k, v in CLASSICAL.items()}, f'{REV}/models/step10_best_classical_params.joblib')
for k, v in CLASSICAL.items():
    joblib.dump(v['model'], f'{REV}/models/step10_{k[0].replace(" ", "_")}_{k[1]}.joblib')


# STEP 11: deep models (Transformer, AstroNet-style CNN, tabular MLP) and training utilities
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

class Embed(nn.Module):
    """(B, L) -> (B, T, d). 'linear' = non-overlapping patches projected linearly (patch=1 is the original per-point projection);
    'conv' = small convolutional stem, then a strided convolution to patches."""
    def __init__(self, d, patch, kind):
        super().__init__()
        self.patch = patch
        if kind == 'conv':
            self.net = nn.Sequential(nn.Conv1d(1, max(8, d // 2), 5, padding=2), nn.GELU(), nn.Conv1d(max(8, d // 2), d, patch, stride=patch))
        else:
            self.net = nn.Conv1d(1, d, patch, stride=patch)
    def forward(self, x):
        return self.net(x.unsqueeze(1)).transpose(1, 2)

class CurveTransformer(nn.Module):
    def __init__(self, views='both', embed='linear', d_model=32, nhead=4, layers=2, ff=128, dropout=0.1,
                 pool='mean', patch_g=5, patch_l=1, lg=2001, ll=201):
        super().__init__()
        self.views, self.pool_kind, self.d = views, pool, d_model
        self.emb_g = Embed(d_model, patch_g, embed) if views in ('global', 'both') else None
        self.emb_l = Embed(d_model, patch_l, embed) if views in ('local', 'both') else None
        tg = lg // patch_g if self.emb_g is not None else 0
        tl = ll // patch_l if self.emb_l is not None else 0
        self.tg, self.tl = tg, tl
        self.pos = nn.Parameter(torch.randn(1, tg + tl, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.attn_pool = nn.Linear(d_model, 1) if pool == 'attn' else None
        self.head = nn.Linear(d_model, 1)
    def tokens(self, g, l):
        parts = []
        if self.emb_g is not None: parts.append(self.emb_g(g))
        if self.emb_l is not None: parts.append(self.emb_l(l))
        return torch.cat(parts, 1) + self.pos
    def forward(self, g, l):
        h = self.encoder(self.tokens(g, l))
        if self.pool_kind == 'attn':
            w = torch.softmax(self.attn_pool(h).squeeze(-1), dim=1).unsqueeze(-1)
            h = (h * w).sum(1)
        else:
            h = h.mean(1)
        return self.head(h).squeeze(-1)
    @torch.no_grad()
    def first_layer_attention(self, g, l, per_head=False):
        """attention received by each token in the FIRST encoder layer; averaged over heads unless per_head=True."""
        self.eval()
        x = self.tokens(g, l)
        _, w = self.encoder.layers[0].self_attn(x, x, x, need_weights=True, average_attn_weights=not per_head)
        return w   # (B, T, T) or (B, H, T, T); rows = query, columns = key

class AstroCNN(nn.Module):
    """AstroNet-style: separate 1-D convolutional columns for the global and local views, concatenated, then fully connected."""
    def __init__(self, base=16, dropout=0.2, views='both'):
        super().__init__()
        self.views = views
        def col(ch_list, k, pk, ps):
            layers, c_in = [], 1
            for c in ch_list:
                layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.ReLU(), nn.Conv1d(c, c, k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(pk, ps)]
                c_in = c
            layers += [nn.AdaptiveAvgPool1d(4), nn.Flatten()]
            return nn.Sequential(*layers), c_in * 4
        self.cg, ng = col([base, 2 * base, 4 * base, 8 * base], 5, 5, 2)
        self.cl, nl = col([base, 2 * base, 4 * base], 5, 7, 2)
        n_in = (ng if views in ('global', 'both') else 0) + (nl if views in ('local', 'both') else 0)
        self.fc = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
    def forward(self, g, l):
        f = []
        if self.views in ('global', 'both'): f.append(self.cg(g.unsqueeze(1)))
        if self.views in ('local', 'both'): f.append(self.cl(l.unsqueeze(1)))
        return self.fc(torch.cat(f, 1)).squeeze(-1)

class TabMLP(nn.Module):
    def __init__(self, n_in, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        mods, c = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(c, hidden), nn.ReLU(), nn.Dropout(dropout)]; c = hidden
        mods += [nn.Linear(c, 1)]
        self.net = nn.Sequential(*mods)
    def forward(self, x, _unused=None):
        return self.net(x).squeeze(-1)

def n_params(m): return sum(p.numel() for p in m.parameters())

def const_loss(y, w):
    """weighted BCE of the best constant predictor: the value a collapsed 'always the same probability' model plateaus at."""
    pi = float(np.mean(y)); ps = w * pi / (w * pi + 1 - pi)
    return float(-(w * pi * np.log(ps) + (1 - pi) * np.log(1 - ps))), float(ps)

def _loader(a, b, y, bs, shuffle, seed=0):
    ds = TensorDataset(torch.tensor(a), torch.tensor(b), torch.tensor(y, dtype=torch.float32))
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, generator=g if shuffle else None)

@torch.no_grad()
def predict_deep(model, a, b, bs=64):
    model.eval(); out = []
    for i in range(0, len(a), bs):
        out.append(torch.sigmoid(model(torch.tensor(a[i:i+bs]).to(DEVICE), torch.tensor(b[i:i+bs]).to(DEVICE))).cpu().numpy())
    return np.concatenate(out)

def train_deep(model, tr, va, lr=1e-3, wd=1e-4, weighted=True, max_epochs=None, patience=None, bs=None, seed=SEED, verbose=False, warmup=3):
    """tr and va are tuples (inputA, inputB, y). AdamW, linear warm-up, gradient clipping at 1.0, early stopping on VALIDATION LOSS.
    Returns the model restored to its best-validation-loss weights and a per-epoch history (losses, gradient norm, validation metrics)."""
    max_epochs = CFG['MAX_EPOCHS'] if max_epochs is None else max_epochs
    patience = CFG['PATIENCE'] if patience is None else patience
    bs = CFG['BATCH'] if bs is None else bs
    set_seed(seed); model = model.to(DEVICE)
    ytr, yva = tr[2], va[2]
    w = float((ytr == 0).sum() / max((ytr == 1).sum(), 1)) if weighted else 1.0
    pw = torch.tensor([w], device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: min(1.0, (e + 1) / warmup))
    dl = _loader(tr[0], tr[1], ytr, bs, True, seed)
    best = (np.inf, None, -1); hist = []
    for ep in range(max_epochs):
        model.train(); tl, gn, nb = 0.0, 0.0, 0
        for a, b, y in dl:
            a, b, y = a.to(DEVICE), b.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(a, b), y, pos_weight=pw)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item(); gn += float(g); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            lv = torch.cat([model(torch.tensor(va[0][i:i+64]).to(DEVICE), torch.tensor(va[1][i:i+64]).to(DEVICE)) for i in range(0, len(va[0]), 64)])
            vloss = F.binary_cross_entropy_with_logits(lv, torch.tensor(yva, dtype=torch.float32, device=DEVICE), pos_weight=pw).item()
            pv = torch.sigmoid(lv).cpu().numpy()
        mt = metrics(yva, pv)
        hist.append(dict(epoch=ep + 1, train_loss=tl / nb, val_loss=vloss, grad_norm=gn / nb, val_score_std=float(pv.std()),
                         val_score_min=float(pv.min()), val_score_max=float(pv.max()), **{f'val_{k}': v for k, v in mt.items()}))
        if verbose:
            print(f"  ep {ep+1:3d} train {tl/nb:.4f} val {vloss:.4f} gnorm {gn/nb:.3f} pr_auc {mt['pr_auc']:.3f} f1 {mt['f1']:.3f} std {pv.std():.3f}")
        if vloss < best[0] - 1e-5:
            best = (vloss, copy.deepcopy(model.state_dict()), ep + 1)
        elif ep + 1 - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    return model, pd.DataFrame(hist), dict(best_epoch=best[2], class_weight=w, best_val_loss=best[0])

def sample_cfgs(space, n, seed):
    rr = random.Random(seed); out = []
    for _ in range(n):
        c = {}
        for k, v in space.items():
            c[k] = v(rr) if callable(v) else rr.choice(v)
        out.append(c)
    return out

def views_data(idx, Gx=None, Lx=None):
    Gx = Gn if Gx is None else Gx; Lx = Ln if Lx is None else Lx
    return (Gx[idx], Lx[idx], Y[idx])
TR, VA, TE = views_data(IDX['train']), views_data(IDX['val']), views_data(IDX['test'])
print('deep-model utilities ready | device:', DEVICE, '| train/val/test sizes:', len(TR[2]), len(VA[2]), len(TE[2]))
_m = CurveTransformer(); print('example Transformer (both views, d=32, ff=128, 2 layers) parameters:', n_params(_m))
print('constant-predictor loss on train with weight n_neg/n_pos: %.4f (probability %.3f)' % const_loss(TR[2], N_NEG / N_POS))


# STEP 12: Transformer sanity checks (a model that cannot memorise 32 curves, or has dead gradients, must not be tuned)
SANITY = {}

# (a) labels and curves are aligned: measured transit depth must track the catalogue depth
print('(a) Spearman(measured central depth, catalogue depth) from Step 7: rho = %.3f' % rho.statistic)
SANITY['spearman_depth'] = float(rho.statistic)

# (b) memorise 16 positives + 16 negatives with no regularisation
rs = np.random.RandomState(SEED)
pos_i = rs.choice(IDX['train'][Y[IDX['train']] == 1], 16, replace=False); neg_i = rs.choice(IDX['train'][Y[IDX['train']] == 0], 16, replace=False)
mi = np.concatenate([pos_i, neg_i]); ga, la, ya = torch.tensor(Gn[mi]).to(DEVICE), torch.tensor(Ln[mi]).to(DEVICE), torch.tensor(Y[mi], dtype=torch.float32).to(DEVICE)
for views in ['local', 'both']:
    set_seed(SEED)
    m = CurveTransformer(views=views, d_model=32, nhead=4, layers=2, ff=128, dropout=0.0, patch_g=5, patch_l=1).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for step in range(400):
        m.train(); opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(m(ga, la), ya); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): acc = ((torch.sigmoid(m(ga, la)) > 0.5).float() == ya).float().mean().item()
    print(f'(b) memorise 32 curves, views={views}: final loss {loss.item():.4f}, accuracy {acc:.3f}', '' if acc > 0.95 else '  <-- FAILED, do not trust any Transformer result')
    SANITY[f'memorise_{views}'] = dict(loss=loss.item(), acc=acc)

# (c) every parameter receives a non-zero gradient
m = CurveTransformer(views='both', dropout=0.0).to(DEVICE); m.train()
F.binary_cross_entropy_with_logits(m(ga, la), ya).backward()
dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum().item() == 0]
print('(c) parameters with missing or zero gradient:', dead if dead else 'none')
SANITY['dead_params'] = dead

# (d) samples in a batch do not influence each other (batch_first layout is correct)
m.eval()
with torch.no_grad():
    full = m(ga, la); single = torch.stack([m(ga[i:i+1], la[i:i+1])[0] for i in range(8)]); perm = torch.randperm(32, device=DEVICE)
    shuffled = m(ga[perm], la[perm])
ok_b = bool(torch.allclose(full[:8], single, atol=1e-4)) and bool(torch.allclose(full[perm], shuffled, atol=1e-4))
print('(d) outputs identical alone vs in a batch and under batch permutation:', ok_b)
SANITY['batch_independent'] = ok_b

# (e) attention extraction works and has the expected shape (first layer, head-averaged and per head)
a_avg = m.first_layer_attention(ga[:2], la[:2]); a_head = m.first_layer_attention(ga[:2], la[:2], per_head=True)
print('(e) attention shapes: head-averaged', tuple(a_avg.shape), '| per head', tuple(a_head.shape), '| rows sum to', float(a_avg[0].sum(-1).mean()))
# (f) the OLD model for comparison: initial output spread on normalised inputs
SANITY['transformer_params_default'] = n_params(CurveTransformer())
json.dump(SANITY, open(f'{REV}/results/step12_sanity_checks.json', 'w'), indent=1, default=str)


# STEP 13: deep-model tuning with the SAME budget (CFG['N_TRIALS'] configurations each, chosen on validation PR-AUC)
TF_SPACE = dict(views=['global', 'local', 'both'], embed=['linear', 'conv'], d_model=[32, 64], nhead=[2, 4], layers=[1, 2, 3],
                ff=[64, 128, 256], dropout=[0.0, 0.1, 0.3], pool=['mean', 'attn'], patch_g=[5, 10], patch_l=[1, 3],
                lr=lambda r: 10 ** r.uniform(-4, -2.5), wd=lambda r: 10 ** r.uniform(-5, -2))
CNN_SPACE = dict(views=['global', 'local', 'both'], base=[8, 16, 32], dropout=[0.0, 0.2, 0.4],
                 lr=lambda r: 10 ** r.uniform(-4, -2.5), wd=lambda r: 10 ** r.uniform(-5, -2))
MLP_SPACE = dict(hidden=[32, 64, 128], layers=[1, 2, 3], dropout=[0.0, 0.1, 0.3],
                 lr=lambda r: 10 ** r.uniform(-4, -2.5), wd=lambda r: 10 ** r.uniform(-5, -2))

def build_deep(kind, c, n_tab=None):
    if kind == 'Transformer':
        return CurveTransformer(views=c['views'], embed=c['embed'], d_model=c['d_model'], nhead=c['nhead'], layers=c['layers'], ff=c['ff'],
                                dropout=c['dropout'], pool=c['pool'], patch_g=c['patch_g'], patch_l=c['patch_l'])
    if kind == 'CNN':
        return AstroCNN(base=c['base'], dropout=c['dropout'], views=c['views'])
    return TabMLP(n_tab, hidden=c['hidden'], layers=c['layers'], dropout=c['dropout'])

def data_for(kind, idx_tr, idx_va, T_=None, Gx=None, Lx=None):
    if kind == 'MLP':
        T_ = T_all if T_ is None else T_
        return (T_[idx_tr], T_[idx_tr], Y[idx_tr]), (T_[idx_va], T_[idx_va], Y[idx_va])
    return views_data(idx_tr, Gx, Lx), views_data(idx_va, Gx, Lx)

def tune_deep(kind, space, seed=SEED):
    cache = f'{REV}/cache/step13_{kind}_trials.joblib'
    if os.path.exists(cache):
        print('loaded cached tuning for', kind); return joblib.load(cache)
    trials, best = [], None
    tr_d, va_d = data_for(kind, IDX['train'], IDX['val'])
    for i, c in enumerate(sample_cfgs(space, CFG['N_TRIALS'], seed)):
        t0 = time.time(); set_seed(seed)
        m = build_deep(kind, c, n_tab=T_all.shape[1])
        m, h, info = train_deep(m, tr_d, va_d, lr=c['lr'], wd=c['wd'], seed=seed)
        pv = predict_deep(m, va_d[0], va_d[1]); mt = metrics(va_d[2], pv)
        trials.append(dict(model=kind, input='tabular' if kind == 'MLP' else 'flux', trial=i, seconds=round(time.time() - t0, 1), params=json.dumps(c, default=str),
                           n_params=n_params(m), best_epoch=info['best_epoch'], val_score_std=float(pv.std()), **{f'val_{k}': v for k, v in mt.items()}))
        print(f"  {kind} trial {i+1}/{CFG['N_TRIALS']}: val pr_auc {mt['pr_auc']:.4f} f1 {mt['f1']:.3f} score-std {pv.std():.3f} params {n_params(m)}")
        if best is None or mt[CFG['SELECT_METRIC']] > best[0]:
            best = (mt[CFG['SELECT_METRIC']], c, copy.deepcopy(m.state_dict()))
    out = dict(cfg=best[1], state=best[2], trials=pd.DataFrame(trials))
    joblib.dump(out, cache)
    return out

DEEP = {}
for kind, space in [('Transformer', TF_SPACE), ('CNN', CNN_SPACE), ('MLP', MLP_SPACE)]:
    print('\n== tuning', kind)
    DEEP[kind] = tune_deep(kind, space)
    TRIAL_TABLES.append(DEEP[kind]['trials'])
    print('best', kind, 'config:', DEEP[kind]['cfg'])
pd.concat(TRIAL_TABLES).to_csv(f'{REV}/results/step10_13_all_trials.csv', index=False)
for k in DEEP:
    torch.save(dict(cfg=DEEP[k]['cfg'], state=DEEP[k]['state']), f'{REV}/models/step13_{k}_best.pt')


# STEP 14: Transformer diagnostics: weighted vs unweighted loss, view ablation, legacy (uncentred) input, loss and gradient-norm curves
BEST_TF = DEEP['Transformer']['cfg']; print('tuned Transformer config:', BEST_TF)
def run_tf(over=None, weighted=True, seed=SEED, Gx=None, Lx=None, bs=None, verbose=False):
    c = dict(BEST_TF); c.update(over or {})
    m = build_deep('Transformer', c)
    tr_d, va_d = views_data(IDX['train'], Gx, Lx), views_data(IDX['val'], Gx, Lx)
    m, h, info = train_deep(m, tr_d, va_d, lr=c['lr'], wd=c['wd'], weighted=weighted, seed=seed, bs=bs, verbose=verbose)
    pv = predict_deep(m, va_d[0], va_d[1]); mt = metrics(va_d[2], pv)
    return m, h, info, pv, mt, n_params(m)

DIAG, CURVES = [], {}
def record(label, over=None, weighted=True, seed=SEED, Gx=None, Lx=None, bs=None):
    m, h, info, pv, mt, npar = run_tf(over, weighted, seed, Gx, Lx, bs)
    w = info['class_weight']; cl, ps = const_loss(Y[IDX['train']], w if weighted else 1.0)
    DIAG.append(dict(run=label, seed=seed, weighted=weighted, class_weight=w, n_params=npar, best_epoch=info['best_epoch'],
                     score_min=pv.min(), score_max=pv.max(), score_std=pv.std(), positive_rate_at_0p5=(pv >= .5).mean(),
                     const_loss=cl, final_train_loss=h.train_loss.iloc[-1], mean_grad_norm=h.grad_norm.mean(), **{f'val_{k}': v for k, v in mt.items()}))
    CURVES[(label, seed)] = (h, cl)
    print(f"{label:40s} seed {seed} | val f1 {mt['f1']:.3f} pr_auc {mt['pr_auc']:.3f} roc {mt['roc_auc']:.3f} | score std {pv.std():.3f} | pos-rate {(pv>=.5).mean():.2f}")
    return m

for s in range(3):                       # weighted vs unweighted, three seeds
    record('tuned, weighted loss', weighted=True, seed=s)
    record('tuned, unweighted loss', weighted=False, seed=s)
for v in ['global', 'local', 'both']:    # view ablation with all else equal
    record(f'view = {v}', over=dict(views=v))
record('legacy input: raw flux (about 1.0), no centring', over=dict(views='global'), Gx=G, Lx=L)
record('faithful old architecture: patch 1, ff 2048, d 32, 2 layers, normalised input',
       over=dict(views='global', embed='linear', d_model=32, nhead=4, layers=2, ff=2048, dropout=0.1, pool='mean', patch_g=1), bs=16)
record('faithful old architecture on raw flux (the failure case)',
       over=dict(views='global', embed='linear', d_model=32, nhead=4, layers=2, ff=2048, dropout=0.1, pool='mean', patch_g=1, lr=1e-3, wd=1e-4), Gx=G, Lx=L, bs=16)
DIAG = pd.DataFrame(DIAG); DIAG.to_csv(f'{REV}/results/step14_transformer_diagnostics.csv', index=False)
print(DIAG[['run', 'seed', 'n_params', 'val_f1', 'val_pr_auc', 'val_roc_auc', 'score_std', 'positive_rate_at_0p5', 'const_loss', 'final_train_loss']].round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for (lab_, sd), (h, cl) in CURVES.items():
    if sd != SEED and not lab_.startswith('tuned'): continue
    if sd != SEED: continue
    axes[0].plot(h.epoch, h.train_loss, label=lab_[:38])
    axes[1].plot(h.epoch, h.grad_norm, label=lab_[:38])
cl_ref = DIAG[DIAG.run == 'tuned, weighted loss'].const_loss.iloc[0]
axes[0].axhline(cl_ref, color='k', ls='--', label='constant-predictor loss (weighted)')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Training loss'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Mean gradient norm (before clipping)'); axes[1].set_yscale('log')
axes[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(f'{REV}/figures/step14_loss_and_gradnorm_curves.png', dpi=200); plt.show()
pd.concat([h.assign(run=k[0], seed=k[1]) for k, (h, _) in CURVES.items()]).to_csv(f'{REV}/results/step14_training_histories.csv', index=False)


# STEP 15: final evaluation on the TEST set (opened once here), bootstrap CIs, McNemar, score distributions, figures
from sklearn.metrics import roc_curve, precision_recall_curve

def load_deep(kind):
    m = build_deep(kind, DEEP[kind]['cfg'], n_tab=T_all.shape[1]).to(DEVICE); m.load_state_dict(DEEP[kind]['state']); m.eval(); return m
FINAL = {}
def reg(name, pv, pt, desc):
    FINAL[name] = dict(val=np.asarray(pv), test=np.asarray(pt), desc=desc)
for (name, tag), d in CLASSICAL.items():
    X = T_all if tag == 'tabular' else FF
    reg(f'{name} ({tag})', d['model'].predict_proba(X[IDX['val']])[:, 1], d['model'].predict_proba(X[IDX['test']])[:, 1], d['params'])
for kind in ['Transformer', 'CNN']:
    m = load_deep(kind)
    reg(f'{kind} (flux)', predict_deep(m, VA[0], VA[1]), predict_deep(m, TE[0], TE[1]), DEEP[kind]['cfg'])
m = load_deep('MLP'); reg('MLP (tabular)', predict_deep(m, T_all[IDX['val']], T_all[IDX['val']]), predict_deep(m, T_all[IDX['test']], T_all[IDX['test']]), DEEP['MLP']['cfg'])
yte, yva = Y[IDX['test']], Y[IDX['val']]
print('test set: %d KOIs (%d confirmed, %d false positive) on %d stars' % (len(yte), yte.sum(), (1 - yte).sum(), len(S['test'])))

# observed metrics (not bootstrap means) on validation and test
rows = []
for n, d in FINAL.items():
    rows.append(dict(model=n, split='validation', **metrics(yva, d['val'])))
    rows.append(dict(model=n, split='test', **metrics(yte, d['test'])))
RES = pd.DataFrame(rows); RES.to_csv(f'{REV}/results/step15_observed_metrics.csv', index=False)
print(RES[RES.split == 'test'].round(4).to_string(index=False))

# paired bootstrap on the test set: the same resampled KOIs for every model
def bootstrap(probs, y, n_boot, seed=SEED):
    rs = np.random.RandomState(seed); N = len(y); out = {k: {m: [] for m in ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']} for k in probs}
    for _ in range(n_boot):
        ii = rs.randint(0, N, N)
        if len(np.unique(y[ii])) < 2: continue
        for k, p in probs.items():
            mt = metrics(y[ii], p[ii])
            for m_ in out[k]: out[k][m_].append(mt[m_])
    return out
BOOT = bootstrap({n: d['test'] for n, d in FINAL.items()}, yte, CFG['N_BOOT'])
rows = []
for n in FINAL:
    obs = metrics(yte, FINAL[n]['test'])
    r = dict(model=n)
    for m_ in ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
        v = np.array(BOOT[n][m_]); r[m_] = obs[m_]; r[m_ + '_ci_low'] = np.percentile(v, 2.5); r[m_ + '_ci_high'] = np.percentile(v, 97.5)
    rows.append(r)
CI = pd.DataFrame(rows); CI.to_csv(f'{REV}/results/step15_test_metrics_with_bootstrap_CI.csv', index=False)
print(f'\nobserved test values with 95% percentile bootstrap CIs ({CFG["N_BOOT"]} resamples):')
print(CI.round(4).to_string(index=False))

# McNemar for every pair: BOTH versions are reported so the paper can name the one it uses
def mcnemar_pair(y, pa, pb):
    ca = ((pa >= CFG['THRESHOLD']).astype(int) == y); cb = ((pb >= CFG['THRESHOLD']).astype(int) == y)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    chi = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else np.nan
    p_chi = stats.chi2.sf(chi, 1) if (b + c) > 0 else np.nan
    p_exact = stats.binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else np.nan
    return dict(a_right_b_wrong=b, a_wrong_b_right=c, chi2_continuity_corrected=chi, p_chi2=p_chi, p_exact_binomial=p_exact)
rows = []
for a, b in itertools.combinations(FINAL, 2):
    rows.append(dict(model_a=a, model_b=b, **mcnemar_pair(yte, FINAL[a]['test'], FINAL[b]['test'])))
MC = pd.DataFrame(rows); MC.to_csv(f'{REV}/results/step15_mcnemar_all_pairs.csv', index=False)
print('\nMcNemar (a few pairs):'); print(MC[MC.model_a.str.contains('Random Forest \\(tabular\\)')].round(6).to_string(index=False))

# confusion matrices and score distributions
cms = {n: confusion_matrix(yte, (d['test'] >= CFG['THRESHOLD']).astype(int), labels=[0, 1]) for n, d in FINAL.items()}
pd.DataFrame({n: dict(TN=c[0, 0], FP=c[0, 1], FN=c[1, 0], TP=c[1, 1]) for n, c in cms.items()}).T.to_csv(f'{REV}/results/step15_confusion_matrices.csv')
n_m = len(FINAL); nc = 3; nr = int(np.ceil(n_m / nc))
fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr)); axes = np.atleast_1d(axes).ravel()
for ax, (n, d) in zip(axes, FINAL.items()):
    ax.hist(d['test'][yte == 0], bins=np.linspace(0, 1, 21), alpha=.6, label='false positive'); ax.hist(d['test'][yte == 1], bins=np.linspace(0, 1, 21), alpha=.6, label='confirmed')
    ax.set_title(n, fontsize=9); ax.set_xlabel('Predicted probability')
axes[0].legend(fontsize=7)
for ax in axes[n_m:]: ax.axis('off')
plt.tight_layout(); plt.savefig(f'{REV}/figures/step15_score_distributions.png', dpi=200); plt.show()
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for n, d in FINAL.items():
    f_, t_, _ = roc_curve(yte, d['test']); axes[0].plot(f_, t_, label=f"{n} ({CI.set_index('model').loc[n,'roc_auc']:.3f})")
    p_, r_, _ = precision_recall_curve(yte, d['test']); axes[1].plot(r_, p_, label=n)
axes[0].plot([0, 1], [0, 1], 'k--'); axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate'); axes[0].legend(fontsize=6)
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].axhline(yte.mean(), color='k', ls='--')
plt.tight_layout(); plt.savefig(f'{REV}/figures/step15_roc_pr_curves.png', dpi=200); plt.show()
fig, ax = plt.subplots(figsize=(11, 4.5)); x = np.arange(len(CI)); wd_ = 0.27
for j, m_ in enumerate(['f1', 'roc_auc', 'pr_auc']):
    ax.bar(x + (j - 1) * wd_, CI[m_], wd_, yerr=[CI[m_] - CI[m_ + '_ci_low'], CI[m_ + '_ci_high'] - CI[m_]], capsize=2, label=m_.upper().replace('_', '-'))
ax.set_xticks(x); ax.set_xticklabels(CI.model, rotation=40, ha='right', fontsize=8); ax.set_ylim(0, 1.05); ax.legend()
plt.tight_layout(); plt.savefig(f'{REV}/figures/step15_metric_bars_with_ci.png', dpi=200); plt.show()
print('Reported alongside every model: threshold', CFG['THRESHOLD'], '| class weights (train):', round(N_NEG / N_POS, 3),
      '| Transformer params:', n_params(load_deep('Transformer')), '| Transformer ff width:', DEEP['Transformer']['cfg']['ff'],
      '| batch size:', CFG['BATCH'], '| dropout:', DEEP['Transformer']['cfg']['dropout'])


# STEP 16: radius / SNR dependence, feature groups, plausible radii, false-positive types, crossed 2x2 comparison
te = IDX['test']; tr = IDX['train']; va = IDX['val']
def tab_subset_probs(name, cols):
    pr = TabPrep(cols).fit(META.iloc[tr]); Z = pr.transform(META)
    m = make_classical(name, CLASSICAL[(name, 'tabular')]['params']).fit(Z[tr], Y[tr])
    return m.predict_proba(Z[va])[:, 1], m.predict_proba(Z[te])[:, 1]
SUBSETS = {'all 8 features': TAB_COLS, 'koi_prad only (radius-only baseline)': ['koi_prad'], 'drop koi_prad': [c for c in TAB_COLS if c != 'koi_prad'],
           'drop SNR (koi_model_snr, snr_computed)': [c for c in TAB_COLS if 'snr' not in c], 'drop koi_prad and both SNRs': [c for c in TAB_COLS if c != 'koi_prad' and 'snr' not in c],
           'catalogue features only (period, duration, depth, prad, model_snr)': CAT_COLS, 'light-curve features only (odd/even, secondary, snr_computed)': LC_COLS}
rows = []
for name in ['Random Forest', 'XGBoost']:
    if (name, 'tabular') not in CLASSICAL: continue
    for sname, cols in SUBSETS.items():
        pv, pt = tab_subset_probs(name, cols)
        rows.append(dict(model=name, features=sname, **{f'val_{k}': v for k, v in metrics(Y[va], pv).items() if k in ('f1', 'pr_auc')}, **{f'test_{k}': v for k, v in metrics(Y[te], pt).items() if k in ('precision', 'recall', 'f1', 'roc_auc', 'pr_auc')}))
FS = pd.DataFrame(rows); FS.to_csv(f'{REV}/results/step16_feature_subset_ablation.csv', index=False)
print(FS.round(4).to_string(index=False))

# plausible radii only (excludes the ~7000 Earth-radius entry and other unphysical radii)
pm = (META.koi_prad.values[te] < CFG['PLAUSIBLE_RADIUS_MAX']) | META.koi_prad.isna().values[te]
rows = [dict(model=n, subset='all test', n=len(te), **{k: v for k, v in metrics(yte, d['test']).items() if k in ('f1', 'roc_auc', 'pr_auc')}) for n, d in FINAL.items()]
rows += [dict(model=n, subset=f"koi_prad < {CFG['PLAUSIBLE_RADIUS_MAX']} (or missing)", n=int(pm.sum()), **{k: v for k, v in metrics(yte[pm], d['test'][pm]).items() if k in ('f1', 'roc_auc', 'pr_auc')}) for n, d in FINAL.items()]
PL = pd.DataFrame(rows); PL.to_csv(f'{REV}/results/step16_plausible_radius.csv', index=False); print('\nPlausible radii:'); print(PL.round(4).to_string(index=False))

# SNR bands (catalogue koi_model_snr) and false-positive type (flags used ONLY for stratifying results, never as inputs)
snr = META.koi_model_snr.values[te]; edges = CFG['SNR_BANDS']
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    bm = (snr >= lo) & (snr < hi)
    for n, d in FINAL.items():
        if bm.sum() == 0: continue
        pred = (d['test'][bm] >= CFG['THRESHOLD']).astype(int); yy = yte[bm]
        rows.append(dict(band=f'{lo}-{hi if hi < 1e8 else "inf"}', model=n, n=int(bm.sum()), n_confirmed=int(yy.sum()), accuracy=(pred == yy).mean(),
                         recall=recall_score(yy, pred, zero_division=0), f1=f1_score(yy, pred, zero_division=0)))
pd.DataFrame(rows).to_csv(f'{REV}/results/step16_snr_bands.csv', index=False); print('\nSNR bands saved ->', f'{REV}/results/step16_snr_bands.csv')
flags = {'not transit-like (nt)': 'koi_fpflag_nt', 'stellar eclipse (ss)': 'koi_fpflag_ss', 'centroid offset (co)': 'koi_fpflag_co', 'ephemeris match (ec)': 'koi_fpflag_ec'}
rows = []
for fl, col in flags.items():
    fm = (META[col].values[te] == 1) & (yte == 0)
    for n, d in FINAL.items():
        if fm.sum() > 0:
            rows.append(dict(false_positive_type=fl, model=n, n=int(fm.sum()), fraction_correctly_rejected=float((d['test'][fm] < CFG['THRESHOLD']).mean())))
FP = pd.DataFrame(rows); FP.to_csv(f'{REV}/results/step16_false_positive_types.csv', index=False)
print(FP.pivot(index='model', columns='false_positive_type', values='fraction_correctly_rejected').round(3).to_string())

# crossed 2 x 2: input type x model family (best configuration of each cell chosen on validation PR-AUC)
def best_of(names): return max(names, key=lambda n: metrics(yva, FINAL[n]['val'])['pr_auc'])
cells = {('tabular', 'classical'): best_of([n for n in FINAL if '(tabular)' in n and n.split(' (')[0] in ('Random Forest', 'XGBoost', 'SVM')]),
         ('tabular', 'neural'): 'MLP (tabular)',
         ('flux', 'classical'): best_of([n for n in FINAL if '(flux)' in n and n.split(' (')[0] in ('Random Forest', 'XGBoost', 'SVM')]),
         ('flux', 'neural'): best_of(['Transformer (flux)', 'CNN (flux)'])}
rows = [dict(input=k[0], family=k[1], model=v, **{a: b for a, b in metrics(yte, FINAL[v]['test']).items() if a in ('precision', 'recall', 'f1', 'roc_auc', 'pr_auc')}) for k, v in cells.items()]
X22 = pd.DataFrame(rows); X22.to_csv(f'{REV}/results/step16_crossed_2x2.csv', index=False)
print('\nCrossed comparison (test):'); print(X22.round(4).to_string(index=False))


# STEP 17: repeated star-level splits (hyperparameters fixed from Steps 10 and 13) with paired tests
rows, pair_rows = [], []
for rep in range(CFG['N_REPEAT_SPLITS']):
    sp = split_stars(1000 + rep); ix = {s: np.where(sp == s)[0] for s in ['train', 'val', 'test']}
    pp = prepare_inputs(META, G, L, ix['train']); yy = Y
    nneg, npos = int((yy[ix['train']] == 0).sum()), int((yy[ix['train']] == 1).sum())
    pr = {}
    for name in ['Random Forest', 'XGBoost']:
        if (name, 'tabular') not in CLASSICAL: continue
        m = make_classical(name, CLASSICAL[(name, 'tabular')]['params'], seed=rep, n_neg=nneg, n_pos=npos).fit(pp['T'][ix['train']], yy[ix['train']])
        pr[name] = m.predict_proba(pp['T'][ix['test']])[:, 1]
        rows.append(dict(rep=rep, model=name, **metrics(yy[ix['test']], pr[name])))
    if len(pr) == 2:
        pair_rows.append(dict(rep=rep, **mcnemar_pair(yy[ix['test']], pr['Random Forest'], pr['XGBoost'])))
    if rep < CFG['N_REPEAT_DEEP']:
        for kind in ['Transformer', 'CNN']:
            c = DEEP[kind]['cfg']; m = build_deep(kind, c)
            trd = (pp['Gn'][ix['train']], pp['Ln'][ix['train']], yy[ix['train']]); vad = (pp['Gn'][ix['val']], pp['Ln'][ix['val']], yy[ix['val']])
            m, _, _ = train_deep(m, trd, vad, lr=c['lr'], wd=c['wd'], seed=rep)
            pv = predict_deep(m, pp['Gn'][ix['test']], pp['Ln'][ix['test']]); rows.append(dict(rep=rep, model=kind, **metrics(yy[ix['test']], pv)))
    print('split', rep, 'done')
RS = pd.DataFrame(rows); RS.to_csv(f'{REV}/results/step17_repeated_splits.csv', index=False)
summ = RS.groupby('model')[['f1', 'roc_auc', 'pr_auc', 'recall', 'precision']].agg(['mean', 'std']).round(4)
print(summ.to_string())
summ.to_csv(f'{REV}/results/step17_repeated_splits_summary.csv')
pd.DataFrame(pair_rows).to_csv(f'{REV}/results/step17_mcnemar_rf_vs_xgb_per_split.csv', index=False)
if {'Random Forest', 'XGBoost'} <= set(RS.model):
    for m_ in ['f1', 'pr_auc', 'roc_auc']:
        a = RS[RS.model == 'Random Forest'].sort_values('rep')[m_].values; b = RS[RS.model == 'XGBoost'].sort_values('rep')[m_].values
        try: w = stats.wilcoxon(a, b)
        except ValueError: w = None
        print(f'RF vs XGBoost, paired over {len(a)} splits, {m_}: mean diff (RF-XGB) = {np.mean(a-b):+.4f}, Wilcoxon p = {w.pvalue if w else float("nan"):.4f}')
    pr_ = pd.DataFrame(pair_rows); print('McNemar p (exact) per split:', pr_.p_exact_binomial.round(4).tolist())
print('NOTE: hyperparameters were chosen once on the main split, so these repeats measure split-to-split variability, not a nested-CV estimate.')


# STEP 18: interpretability, tuning-budget table, and archive of every setting
# (a) permutation importance on the TEST set (a model-agnostic, held-out measure; NOT the impurity-based importance)
rs = np.random.RandomState(SEED); rows = []
for name in ['Random Forest', 'XGBoost']:
    if (name, 'tabular') not in CLASSICAL: continue
    m = CLASSICAL[(name, 'tabular')]['model']; Xt = T_all[IDX['test']]; base = metrics(yte, m.predict_proba(Xt)[:, 1])
    for j, c in enumerate(TAB_COLS):
        d_pr, d_f1 = [], []
        for _ in range(30):
            Xp = Xt.copy(); Xp[:, j] = Xp[rs.permutation(len(Xp)), j]
            mt = metrics(yte, m.predict_proba(Xp)[:, 1]); d_pr.append(base['pr_auc'] - mt['pr_auc']); d_f1.append(base['f1'] - mt['f1'])
        rows.append(dict(model=name, feature=c, drop_pr_auc=np.mean(d_pr), sd_pr_auc=np.std(d_pr), drop_f1=np.mean(d_f1), sd_f1=np.std(d_f1)))
PI = pd.DataFrame(rows); PI.to_csv(f'{REV}/results/step18_permutation_importance.csv', index=False); print(PI.round(4).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name in zip(axes, PI.model.unique()):
    d = PI[PI.model == name].sort_values('drop_pr_auc'); ax.barh(d.feature, d.drop_pr_auc, xerr=d.sd_pr_auc); ax.set_title(name); ax.set_xlabel('Drop in test PR-AUC when the feature is permuted (30 repeats)')
plt.tight_layout(); plt.savefig(f'{REV}/figures/step18_permutation_importance.png', dpi=200); plt.show()

# (b) Transformer attention: FIRST encoder layer, averaged over heads, attention RECEIVED by each token (mean over query rows)
tfm = load_deep('Transformer'); cfgT = DEEP['Transformer']['cfg']
def att_received(idx):
    out = []
    for i in range(0, len(idx), 8):
        j = idx[i:i+8]; a = tfm.first_layer_attention(torch.tensor(Gn[j]).to(DEVICE), torch.tensor(Ln[j]).to(DEVICE)).mean(1).cpu().numpy(); out.append(a)
    return np.concatenate(out)
def expand(att, patch, length):
    e = np.repeat(att, patch, axis=1); e = e[:, :length]
    return np.pad(e, ((0, 0), (0, max(0, length - e.shape[1]))), mode='edge')
te_idx = IDX['test']; pt = FINAL['Transformer (flux)']['test']
groups = {'confirmed, predicted confirmed': te_idx[(yte == 1) & (pt >= .5)], 'false positive, predicted false positive': te_idx[(yte == 0) & (pt < .5)]}
panels = []
if cfgT['views'] in ('global', 'both'): panels.append(('global', np.linspace(-0.5, 0.5, Gn.shape[1]), Gn, cfgT['patch_g'], 'Orbital phase', slice(0, tfm.tg)))
if cfgT['views'] in ('local', 'both'): panels.append(('local', np.linspace(-2, 2, Ln.shape[1]), Ln, cfgT['patch_l'], 'Time from mid-transit (durations)', slice(tfm.tg, tfm.tg + tfm.tl)))
fig, axes = plt.subplots(len(groups), len(panels), figsize=(6.5 * len(panels), 3.8 * len(groups)), squeeze=False)
for r_, (gname, gi) in enumerate(groups.items()):
    if len(gi) == 0: continue
    att = att_received(gi[:64])
    for c_, (vname, xs, arr, patch, xl, sl) in enumerate(panels):
        ax = axes[r_][c_]; a = expand(att[:, sl], patch, arr.shape[1]).mean(0)
        ax.plot(xs, arr[gi[:64]].mean(0), color='tab:blue', lw=1.2); ax.set_ylabel('Mean normalised flux (blue)', color='tab:blue'); ax.set_xlabel(xl)
        ax2 = ax.twinx(); ax2.plot(xs, a, color='tab:orange', lw=1.2); ax2.set_ylabel('Attention received (orange)', color='tab:orange'); ax.set_title(f'{gname}, {vname} view (first layer, head-averaged)', fontsize=9)
plt.tight_layout(); plt.savefig(f'{REV}/figures/step18_attention_vs_flux.png', dpi=250); plt.show()

# (c) tuning-budget table: identical budget for every model
TT = pd.concat(TRIAL_TABLES); sm = 'val_' + CFG['SELECT_METRIC']
bud = TT.groupby(['model', 'input']).agg(configurations=('trial', 'count'), best_validation_metric=(sm, 'max'), total_minutes=('seconds', lambda s: round(s.sum() / 60, 1))).reset_index()
bud['selection_metric'] = CFG['SELECT_METRIC']; bud['threshold'] = CFG['THRESHOLD']
bud.to_csv(f'{REV}/results/step18_tuning_budget_table.csv', index=False); print('\n', bud.to_string(index=False))

# (d) archive: settings, seeds, versions, search spaces, best configurations
import platform, sklearn, scipy
ver = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, torch=torch.__version__)
try:
    import astropy; ver['astropy'] = astropy.__version__
except Exception: pass
if HAVE_XGB:
    import xgboost; ver['xgboost'] = xgboost.__version__
arch = dict(config=CFG, versions=ver, seed=SEED, files=PATHS, search_spaces=dict(classical={k: {a: str(b) for a, b in v.items()} for k, v in SPACES.items()},
            transformer={k: str(v) for k, v in TF_SPACE.items()}, cnn={k: str(v) for k, v in CNN_SPACE.items()}, mlp={k: str(v) for k, v in MLP_SPACE.items()}),
            best_classical={f'{k[0]} ({k[1]})': v['params'] for k, v in CLASSICAL.items()}, best_deep={k: v['cfg'] for k, v in DEEP.items()},
            sample=dict(n_kois=len(META), n_stars=int(META.kepid.nunique()), confirmed=int(META.label.sum()), false_positive=int((1 - META.label).sum())))
json.dump(arch, open(f'{REV}/results/step18_archive_settings.json', 'w'), indent=1, default=str)
print('archive written:', f'{REV}/results/step18_archive_settings.json'); print(ver)
print('\nDONE. Everything is in', REV, '- send me the printed tables of Steps 2, 8, 12, 14, 15, 16, 17 and the figure files.')
