COMPARING TRANSFORMER AND CLASSICAL MACHINE-LEARNING MODELS FOR EXOPLANET
CANDIDATE VETTING USING KEPLER TRANSIT LIGHT CURVES
================================================================================

A comparative study of classical machine learning (Random Forest, XGBoost,
SVM) and a Transformer encoder for identifying exoplanet transit signals in
Kepler light curves.


TABLE OF CONTENTS
------------------
1. Overview
2. Key Findings
3. Dataset
4. Methodology
5. Evaluation and Statistical Analysis
6. Results
7. Repository Structure
8. Reproducing the Analysis
9. Limitations and Future Work
10. Citation
11. Data Acknowledgment
12. Related Work
13. License


OVERVIEW
--------

This repository contains the code, notebooks, figures, and statistical
evaluation for a comparative study of classical machine-learning and
Transformer-based approaches to automated exoplanet candidate vetting using
Kepler transit light curves.

Research question: Does a small Transformer that learns directly from
phase-folded light curves outperform classical machine-learning models when
informative engineered features are already available?

Four models were evaluated on the same held-out test set:

- Random Forest  : Engineered features
- XGBoost        : Engineered features
- SVM            : Engineered features (scaled)
- Transformer    : Raw phase-folded light curve


KEY FINDINGS
------------

On the sealed test set of 143 objects:

- Random Forest obtained the highest F1 score (0.8974) among the four models.
- XGBoost obtained the highest ROC-AUC (0.9505) and PR-AUC (0.9590).
- Transformer obtained the highest recall (1.0000), but at a substantially
  higher overall error rate than Random Forest -- see the Evaluation and
  Statistical Analysis section below.
- Overall, the results do not show a general performance advantage for the
  Transformer over classical models on this dataset, despite it operating
  directly on raw light curves without engineered features.


DATASET
-------

This project uses data associated with NASA's Kepler mission, accessed via
the NASA Exoplanet Archive (https://exoplanetarchive.ipac.caltech.edu/).

Starting from a labeled Kepler catalog, a working sample of 950 objects was
selected for the experiment and split as follows:

- Training:   665
- Validation: 142
- Test:       143
- Total:      950

Note: The test set was sealed. It was not used for model selection or
tuning, and was opened only once, for the final evaluation reported here.

Kepler and KOI catalog data can be retrieved programmatically through the
Archive's Table Access Protocol (TAP) service
(https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html).


METHODOLOGY
-----------

Feature Representations

Classical models (Random Forest, XGBoost, SVM) used a compact, engineered
feature set:

- Orbital period
- Transit duration
- Transit depth
- Planet radius
- Model signal-to-noise ratio (SNR)
- Odd/even transit depth ratio
- Secondary eclipse depth
- Computed SNR proxy

Missing values were imputed using medians computed from the training set
only. The SVM additionally used feature scaling fit on the training data.

Transformer models received phase-folded, normalized light curves as
fixed-length sequences of 2,001 flux values, with no additional temporal
downsampling applied.

Model Architecture (Transformer)

- Embedding dimension: 32
- Attention heads: 4
- Encoder layers: 2
- Learned positional embeddings
- Mean pooling across the sequence
- Binary classification output

The architecture is a small encoder-based model inspired by recent
deep-learning work on exoplanet light curves, including Salinas et al.
(2025), and was intentionally kept compact given the size of the dataset
and the available compute.

Random Forest, XGBoost, and SVM used standard implementations -- see
src/models.py for exact hyperparameters.

Training

The Transformer was trained with:

- Loss: BCEWithLogitsLoss, with positive-class weighting derived from the
  training set
- Optimizer: Adam (learning rate 1e-3, weight decay 1e-4)
- Duration: 30 epochs

Weight decay was added after reviewing training/validation performance
during development. Training and evaluation were run in a cloud notebook
environment, using a free-tier Google Colab GPU when available.


EVALUATION AND STATISTICAL ANALYSIS
------------------------------------

Models were evaluated on the held-out test set using precision, recall, F1
score, ROC-AUC, and PR-AUC. ROC and precision-recall curves were generated
from the test-set probability predictions.

Bootstrap Confidence Intervals

For F1 score and PR-AUC, 5,000 bootstrap resamples (each the same size as
the test set) were drawn per model. 95% confidence intervals were taken as
the 2.5th-97.5th percentiles of the resulting bootstrap distributions.

McNemar's Test

McNemar's test compared the paired classification errors of Random Forest
and the Transformer -- the strongest classical model by F1, and the direct
light-curve-based deep-learning model -- on the same 143 test objects.

                             RF Correct    RF Incorrect
    Transformer Correct          70              8
    Transformer Incorrect        57              8

- Test statistic: 8.0
- p-value: 3.16 x 10^-10

The two models' error patterns differ significantly. For context: the table
above implies an overall test-set accuracy of approximately 88.8% (127/143)
for Random Forest versus approximately 54.5% (78/143) for the Transformer.
This suggests the Transformer's perfect recall likely reflects a strong
bias toward predicting the positive class, rather than uniformly strong
discrimination -- worth addressing directly when interpreting the recall
result.


RESULTS
-------

The analysis reported the following headline results on the sealed test
set:

- Random Forest - F1 score: 0.8974 (highest among all models)
- XGBoost - ROC-AUC: 0.9505 (highest among all models)
- XGBoost - PR-AUC: 0.9590 (highest among all models)
- Transformer - Recall: 1.0000 (highest among all models)

Read together with the McNemar's test result above, this shows that while
the Transformer catches every true positive in the test set, it does so at
a substantially higher overall error rate than Random Forest -- so its high
recall should not be read as an overall performance win.

Figures

The following visualizations are included in the figures/ directory:

- final_test_set_grouped_bar_chart.png
    Test-set performance across all models and metrics
- final_test_set_roc_curves.png
    ROC curves on the sealed test set
- final_test_set_precision_recall_curves.png
    Precision-recall curves on the sealed test set
- transformer_attention_visualization.png
    Attention weights learned by the Transformer over the phase-folded
    light curve
- classical_feature_importance.png
    Feature importance from the Random Forest / XGBoost models
- model_interpretability_comparison.png
    Comparing interpretability across the classical and deep-learning
    approaches


REPOSITORY STRUCTURE
---------------------

kepler-exoplanet-ml-comparison/
|
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- .gitignore
|
|-- notebooks/
|   |-- 1_data_pipeline.ipynb
|   |-- 2_data_preperation.ipynb
|   `-- 3_models_evaluations_figures.ipynb
|
|-- figures/
|   |-- final_test_set_grouped_bar_chart.png
|   |-- final_test_set_roc_curves.png
|   |-- final_test_set_precision_recall_curves.png
|   |-- transformer_attention_visualization.png
|   |-- classical_feature_importance.png
|   `-- model_interpretability_comparison.png
|
`-- results/
    |-- master_results_paper_table.csv
    |-- bootstrap_confidence_intervals.csv
    `-- mcnemar_pairwise_comparisons.csv

All code is in the three notebooks. There is no separate src/ folder.


REPRODUCING THE ANALYSIS
--------------------------

The analysis can be reproduced in a Python/Jupyter or Google Colab
environment.

1. Clone the repository

    git clone https://github.com/rehmatbakshi-colab/kepler-exoplanet-ml-comparison.git
    cd kepler-exoplanet-ml-comparison

2. Install dependencies

    pip install -r requirements.txt

3. Obtain the Kepler data

Download the required Kepler/KOI catalog data from the NASA Exoplanet
Archive using the documented archive interface or TAP service. This
repository does not distribute the complete raw Kepler archive or large
light-curve files.

4. Run the notebooks in order

    notebooks/1_data_pipeline.ipynb
    notebooks/2_data_preperation.ipynb
    notebooks/3_models_evaluations_figures.ipynb

Run the first cell of each notebook before any other cell. The notebooks
were written for Google Colab and expect the project folder
/content/drive/MyDrive/Exoplanet_Project in Google Drive.
The notebooks document the data preparation, feature engineering, model
training, Transformer training, final evaluation, statistical analysis, and
figure generation.

Common errors

- "ValueError: Mountpoint must not already contain files" when mounting
  Google Drive: a previous mount attempt left files in /content/drive. Use
  Runtime > Disconnect and delete runtime, reconnect, and run the mount
  cell first.
- "FileNotFoundError: Project folder not found": create the folder
  My Drive/Exoplanet_Project in Google Drive and keep the outputs of
  notebooks 1 and 2 (graph/, models/) inside it.
- "NameError: name 'light_curves' is not defined": the runtime was
  restarted and earlier cells were not rerun. Run the notebook from the top.
- "TimeDeltaMissingUnitWarning" printed many times while processing light
  curves: this is a harmless lightkurve warning, not an error.


LIMITATIONS AND FUTURE WORK
-----------------------------

- Dataset size: With 950 labeled objects (143 in the sealed test set),
  results -- and the bootstrap confidence intervals around them -- should
  be interpreted with appropriate caution given the limited sample.
- Compute budget: Transformer training relied on a free-tier Colab GPU,
  which constrained model size (32-dim embeddings, 2 encoder layers) and
  how extensively hyperparameters could be explored.
- Recall vs. overall accuracy: The Transformer's perfect recall coincides
  with a much lower implied accuracy than Random Forest, suggesting it
  favors the positive class rather than discriminating well overall --
  worth further analysis (e.g., examining its predicted-probability
  distribution).
- Future work: evaluating on TESS light curves, testing larger or
  pretrained Transformer variants, combining engineered features with the
  light curve in a hybrid model, and extending the pairwise statistical
  comparison beyond Random Forest vs. Transformer.


CITATION
--------

If you use this repository or build on this analysis, please cite:

    Bakshi, R. Comparing Transformer and Classical Machine-Learning Models
    for Exoplanet Candidate Vetting Using Kepler Transit Light Curves.

A complete bibliographic citation will be added once the manuscript is
submitted or published.


DATA ACKNOWLEDGMENT
---------------------

This research made use of the NASA Exoplanet Archive:

    "This research has made use of the NASA Exoplanet Archive, which is
    operated by the California Institute of Technology, under contract
    with the National Aeronautics and Space Administration under the
    Exoplanet Exploration Program."

The Archive also requests that users cite Christiansen et al. (2025) as its
current published reference -- see the NASA Exoplanet Archive
(https://exoplanetarchive.ipac.caltech.edu/) for citation guidance.


RELATED WORK
------------

This project builds on prior applications of machine learning to exoplanet
detection and validation:

- Shallue & Vanderburg (2018) -- deep learning for weak Kepler transit
  signals
- Valizadegan et al. (2022) -- ExoMiner, an automated validation model for
  Kepler planet candidates
- Salinas et al. (2025) -- deep-learning analysis of TESS light curves
- Guerrero et al. (2021) -- AstroNet-triage for TESS candidate vetting


LICENSE
-------

This project is licensed under the MIT License 