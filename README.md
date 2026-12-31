# Tabular vs phase-folded flux representations for Kepler exoplanet vetting

Code, results, figures and split lists for the crossed comparison of classical models (Random Forest, XGBoost, SVM), an MLP, a CNN and a compact Transformer on two input representations (8 tabular features, phase-folded flux).

## Sample
- Cumulative KOI table: 9,564 KOIs on 8,214 stars. CONFIRMED or FALSE POSITIVE: 7,586 KOIs. With a downloaded Kepler FITS light curve: 1,360 KOIs on 950 stars (`results/` funnel in notebook Step 3).
- 4 KOIs failed light-curve quality checks, leaving **1,356 KOIs on 947 stars** (895 CONFIRMED, 461 FALSE POSITIVE).
- Star-level grouped, stratified split (seed 42): 662 / 142 / 143 stars = 952 / 195 / 209 KOIs (train / validation / test). Examples are KOIs. The test set is opened once (Step 15).

## Layout
- `notebooks/Revision pipeline Steps 1-18.ipynb` (and `.py`): full pipeline, Google Colab, run top to bottom. Master seed `SEED = 42` (CFG, Step 1). Bootstrap N = 5000. Repeated splits: 10 (classical), 3 (deep).
- `notebooks/Regenerate figures one cell.py`: regenerates Figs 4, 5, 10, 15, 16 from cached outputs (Step 19).
- `data/koi_to_split_mapping.csv`: kepoi_name, KEPID, disposition, label, split.
- `data/final_sample_metadata_period_epoch_disposition.csv`: KOI catalogue columns for the sample (period, epoch, duration, disposition, ...).
- `data/kepler_lightcurve_processing_status.csv`: one row per KOI that had a Kepler FITS light curve (1,360), with its processing status (`ok` or the quality-check failure). This is the KOI-to-light-curve table; FITS files themselves are fetched from MAST by KEPID.
- `results/`: test metrics with bootstrap CIs, confusion matrices, McNemar for all 36 pairs, repeated-split results, Tables 1 and 2.
- `figures/`: paper figures.

## Reproducing
`pip install -r requirements.txt`, download the KOI cumulative table from the NASA Exoplanet Archive and the Kepler light curves (FITS, via MAST), set the paths at the top of the notebook, and run the steps in order. Raw FITS files and trained weights are not stored here.

## Data
NASA Exoplanet Archive (KOI cumulative table) and MAST Kepler light curves.
