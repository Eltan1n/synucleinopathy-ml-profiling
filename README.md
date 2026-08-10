# Single-Cell Phenotypic Profiling of Alpha-Synuclein Aggregation

## 📌 Project Overview
This repository contains a computational proof-of-concept pipeline for the phenotypic profiling of single cells in a neurodegeneration model. Utilizing high-content imaging data, this project classifies cells into three distinct conditions—**CONTROL**, **3xSNCA** (genetic overexpression), and **OLIGOMER** (exogenous treatment)—based on their morphological and organelle-specific (mitochondrial/lysosomal) readouts.

The pipeline emphasizes biological validity and robust machine learning practices, specifically addressing technical artifacts such as batch effects across different imaging plates.

## 🧬 Dataset
The analysis is performed on a dataset comprising **~89,500 live single cells** extracted from 9 multi-well plates. 
* **Features:** 43 biological readouts (e.g., TMRM intensity, Lysotracker texture, nuclear morphology).
* **Conditions:** 
  * `CONTROL`: Baseline healthy state.
  * `3xSNCA`: Triplication of the SNCA gene (robust disease phenotype).
  * `OLIGOMER`: Acute exogenous alpha-synuclein pre-formed fibrils (PFF) treatment.

*Note: Raw data files are excluded from this repository due to size constraints. The pipeline expects pre-gated tabular `.xlsx` files from high-content imaging systems.*

## 🛠️ Methodology & Pipeline
The project is structured into three main computational steps, executed via Python (`pandas`, `scikit-learn`, `seaborn`):

1. **Exploratory Data Analysis (EDA) & Data Integration:**
   * Aggregated 9 disparate experimental files into a unified single-cell matrix.
   * Handled biologically meaningful missing values (e.g., true absence of detected organelles vs. segmentation failures).
2. **Baseline Random Forest Classifier:**
   * Trained an initial Random Forest model to predict the cellular condition.
   * Implemented a strict **Leave-One-Plate-Out Cross-Validation (Plate-CV)** strategy. This prevented the model from superficially memorizing technical batch effects (plate-to-plate variation) and forced it to learn true biological generalization.
3. **Hyperparameter Tuning:**
   * Optimized model parameters using `RandomizedSearchCV` against a macro-F1 scoring metric to ensure balanced representation across the ambiguous `CONTROL` and `OLIGOMER` boundary.

## 📊 Key Biological Insights
* **Phenotypic Distinctness:** The model highly accurately identifies the `3xSNCA` condition (F1-Score: ~0.84), corroborating the stable and distinct phenotypic shift caused by genetic overexpression.
* **Treatment Overlap:** As expected biologically, the `OLIGOMER` acute treatment shows more heterogeneity and overlaps with the `CONTROL` state.
* **Batch Effect Detection:** The Plate-CV strategy successfully isolated a significant domain shift in Plate 1, highlighting the necessity of rigorous validation in automated high-throughput imaging pipelines.
* **Primary Disease Signatures (Feature Importance):** The model's decision-making was driven by biologically highly relevant markers (see `rf_tuned_feature_importance_top20.png`):
  * **Nuclear Stress (`Intensity Nucleus HOECHST`):** The top predictive feature, indicating nuclear morphological changes and chromatin remodeling characteristic of neurodegenerative stress.
  * **Membrane Integrity (`Sytox Green`):** Highlights early stages of membrane permeability and cellular distress before cell death.
  * **Protein Aggregation (`Relative Spot Intensity`):** Direct quantification of localized pathogenic clusters (alpha-synuclein accumulations).
  * **Lysosomal Burden (`Lyso texture`):** Reflects the overactivation of the autophagy-lysosomal pathway as the cell attempts to degrade misfolded protein aggregates.
 
  
## 🚀 Future Directions
* **Spatial Modeling:** Transitioning from single-cell tabular data to modeling spatial relationships and cell-cell interactions within 3D organoid architectures.
* **Covariate Correction:** Integrating batch-correction algorithms (e.g., Harmony, ComBat) directly into the feature space to mitigate plate-level illumination and staining variances.

## 📁 Repository Structure
* `main_analysis.py` - EDA and data aggregation.
* `model_training.py` - Baseline Random Forest and Plate-CV validation.
* `model_tuning.py` - Hyperparameter optimization pipeline.
* `EDA_Plots/` - Visualizations of feature distributions and class balance.
* `ML_Outputs/` - Confusion matrices and feature importance graphs.
