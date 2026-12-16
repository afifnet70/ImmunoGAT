# ImmunoGAT

**Language Model Guided Protein Representation for Identifying Immunogenic Peptides Using a Graph Attention Network**

ImmunoGAT is a prior-guided graph attention network that identifies immunogenic peptides from amino acid sequence alone. Peptides are encoded with a frozen protein language model (PLM), a small open-weight LLM selects the most informative embedding dimensions, and those dimensions become the nodes of a feature graph on which attention is biased by their correlations.

On a balanced set of 492 peptides, the model reaches a test accuracy of 87.84%, a precision of 96.67%, an AUC of 92.26% and an MCC of 0.7707, trains in 9.8 seconds and occupies 622.8 KB.

This repository contains the code used for all experiments reported in the manuscript.

---

## Repository contents

| File | Description |
|---|---|
| `immunogat_esm2_pipeline.py` | Full pipeline with ESM-2: feature extraction, three feature selectors, ImmunoGAT over 10 runs, all metrics, learning curves, confusion matrices, ROC/PR curves, t-SNE stages, feature-graph visualisation, LIME and SHAP residue attributions. |
| `immunogat_plm_comparison.py` | The same pipeline repeated with four alternative PLMs (ProtT5-XL, ProtBERT, Ankh-base, ProstT5) and the three selectors, producing the cross-PLM comparison table and figure. ESM-2 is not re-run here. |

Each script is self-contained and can be pasted into a single Colab cell or run directly with `python`.

---

## Data

**The dataset is not distributed in this repository. It is available from the authors upon reasonable request** — contact the address under **Contact** below.

The collection is the balanced benchmark of 492 unique peptides (246 immunogenic, 246 non-immunogenic) compiled by Afif et al., *Network Modeling Analysis in Health Informatics and Bioinformatics* (2026), DOI: [10.1007/s13721-026-00839-8](https://doi.org/10.1007/s13721-026-00839-8).

Once you have the file, place it next to the scripts as `Balanced_Immunogenic_Peptide_dataset.csv`. The scripts expect at least:

| Column | Description |
|---|---|
| `peptide` | Amino acid sequence, 20 standard residues |
| `label` | 1 = immunogenic, 0 = non-immunogenic |

If the file is not found, the scripts look for any `*Immunogenic*.csv` in the working directory and otherwise open a Colab upload box, so the path can also be supplied at run time.

---

## Requirements

- Python 3.9+
- PyTorch, transformers, scikit-learn, pandas, numpy, matplotlib, networkx
- `lime`, `shap` (explainability stage of the ESM-2 script only)
- `sentencepiece`, `protobuf` (tokenizers of the T5/BERT-family PLMs)
- A CUDA GPU is strongly recommended. All reported results were produced on a single NVIDIA Tesla T4 in Google Colab.

Missing packages among `transformers`, `lime`, `shap`, `networkx`, `sentencepiece` and `protobuf` are installed automatically on first run.

```bash
pip install torch transformers scikit-learn pandas numpy matplotlib networkx lime shap sentencepiece protobuf
```

No API keys are needed. ESM-2, the alternative PLMs and the Qwen2.5 selector all run locally and are downloaded from Hugging Face on first use.

---

## Usage

```bash
python immunogat_esm2_pipeline.py        # main experiment, figures and explanations
python immunogat_plm_comparison.py       # four alternative PLMs
```

To check that the code runs end to end without the dataset in place, set the fast flag. This uses 2 runs, 3 epochs and mock embeddings, so it exercises every stage of the pipeline but is **not** suitable for reporting results:

```bash
PEP_FAST=1 python immunogat_esm2_pipeline.py
```

PLM embeddings are cached as `.npy` files after the first extraction, so later runs skip that step.

---

## Method summary

**Feature extraction.** Peptides are embedded with frozen ESM-2 (`esm2_t33_650M_UR50D`) and mean-pooled over residue positions only, with the start and end tokens dropped, giving a 492 x 1280 matrix. The comparison script does the same for ProtT5-XL, ProtBERT, Ankh-base and ProstT5.

**Feature selection (K = 64).** Each selector is fitted on the training peptides only, after standardisation with training statistics:

- *mRMR* — greedy maximum relevance (mutual information with the label) minus mean absolute correlation with features already chosen.
- *LASSO* — L1-penalised linear model with the penalty chosen by five-fold cross-validation; features ranked by absolute coefficient.
- *LLM-guided* — the 300 candidates with the largest class effect size are each described to a locally run `Qwen2.5-1.5B-Instruct` by their class means, Cohen's d, mutual information and redundancy. The score is the expected value over the model's probabilities for the digit tokens 0–9, rather than a sampled answer. The model therefore sees only summary statistics of the training split.

**ImmunoGAT.** Each selected feature becomes a token of dimension 96. Four prior-guided graph attention layers apply GATv2 scoring plus a learnable multiple of a fixed correlation prior (k = 16 neighbours), followed by a gated residual and a feed-forward block. The readout concatenates attention pooling, mean, max and the layer-1 mean, and an MLP head is combined with a linear shortcut over the raw 64 features. Training uses label smoothing, feature dropout, input noise, R-Drop consistency and an exponential moving average of the weights, which is the copy used for validation, early stopping and testing.

**Evaluation.** Ten independent runs, each with a fresh stratified 70/15/15 split and initialisation; up to 100 epochs with early stopping at patience 7. Reported metrics are accuracy, precision, recall, F1, AUC, PR-AUC, CSI, Cohen's kappa, MCC and log-loss, together with epochs, training time and stored model size, as mean ± SD over the runs.

Hyperparameters were tuned with Optuna on the training and validation peptides only; the selected values are hard-coded in the `HP` dictionary of both scripts.

---

## Outputs

`immunogat_esm2_pipeline.py` writes to `immunogat_outputs/` (and a matching `.zip`):

- `immunogat_runs.csv`, `immunogat_summary_mean_std.csv` — per-run metrics and the mean ± SD summary
- `fig_loss_accuracy_curves.pdf`, `fig_confusion_matrices.pdf`, `fig_roc_pr_curves.pdf`
- `fig_tsne_stages.pdf` — representations before extraction, after extraction, after each selector and after prediction
- `fig_inner_graph.pdf` — correlation prior next to the learned attention graphs at layers 1 and 4
- `fig_lime_examples.pdf`, `fig_shap_examples.pdf`, `fig_amino_acid_importance.pdf`, `residue_attributions.csv`
- `immunogat_best_run0.pt` — weights, selected feature indices and scaler statistics of the best configuration

`immunogat_plm_comparison.py` writes to `immunogat_plm_outputs/`: per-run and summary CSVs over all PLM x selector pairs, and `fig_plm_comparison.pdf`.

All figures are vector PDFs.

---

## Notes and limitations

The dataset is small (74 test peptides per run), so a single peptide shifts accuracy by about 1.4 points; metrics should be read together rather than individually. Length is nearly constant across the collection and almost every peptide begins with methionine, which is reflected in the residue attributions: the position-1 methionine receives the largest attribution in both LIME and SHAP but is shared by both classes and is not a marker of immunogenicity. Residue attributions describe the behaviour of this pipeline on this dataset, not a biological mechanism. The baselines were run once with default settings, so the results should be read as a careful case study rather than proof of superiority over well-tuned conventional classifiers.

---

## Citation

If you use this code, please cite the manuscript:

```bibtex
@article{afif_immunogat,
  title   = {Language Model Guided Protein Representation for Identifying
             Immunogenic Peptides Using a Graph Attention Network},
  author  = {Afif, Mahin Montasir and Liew, Tze Hui and Rahman, Mahfujur and
             Kabir, K M Tahsin and Rahaman, Md. Obaidur and
             Kashem, Mohammod Abul and Sarker, Md. Shakowat Zaman},
  year    = {2026},
  note    = {Under review}
}
```

and the dataset:

```bibtex
@article{afif_dataset_2026,
  title   = {Advancing immunogenic peptide identification using explainable
             machine learning framework for rational vaccine design},
  author  = {Afif, Mahin Montasir and Kabir, K. M. Tahsin and Rahman, Mahfujur and
             Gomes, Dipta Justin and Tanvir, Kazi and Ahmmed, Md. Mortuza and
             Rahaman, Md. Obaidur and Uddin, Jasim},
  journal = {Network Modeling Analysis in Health Informatics and Bioinformatics},
  volume  = {15},
  number  = {1},
  pages   = {181},
  year    = {2026},
  doi     = {10.1007/s13721-026-00839-8}
}
```

---

## Contact

Mahin Montasir Afif — afif@uttarauniversity.edu.bd
Department of Computer Science and Engineering, Uttara University, Dhaka, Bangladesh

Corresponding author: Tze Hui Liew — thliew@mmu.edu.my
