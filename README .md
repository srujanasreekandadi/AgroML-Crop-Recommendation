# 🌱 AgroML: Crop Recommendation Based on Climatic and Water Resource Analysis Using Hybrid Ensemble Models

AgroML is an academic machine learning project that explores crop recommendations based on agricultural and climatic conditions in **Andhra Pradesh and Telangana, India**. It compares six machine learning and deep learning models and provides an interactive, experimental crop recommendation interface in Google Colab.

**Research presentation:** 6th National Virtual Conference on Recent Advances in Technology & Engineering (CRATE-2026), VEMU Institute of Technology, 1–2 April 2026.

## Project team

- Kandadi Srujana Sree
- Malepati Deenatha
- Mysore Mokshitha
- Netha Tejasree
- Nallam Usha Rani

**Department:** Computer Science and Engineering  
**College:** VEMU Institute of Technology, P. Kothakota, Andhra Pradesh, India.

## Project objectives

- Analyze agricultural and climatic features and prepare a crop classification dataset.
- Train and compare six models using common performance metrics.
- Identify the best-performing model and provide interactive crop recommendations.
- Explore data-driven agricultural decision support.

## Dataset

[View dataset](data/crop_prediction_dataset_ap_telangana.csv)

| Dataset information | Details |
| --- | --- |
| Records | 17,700 |
| Columns | 16 |
| Coverage | Andhra Pradesh (26 districts) and Telangana (33 districts) |
| Target | `target_crop` |
| Crop classes | Maize, Paddy, Cotton, Groundnut, Pulses, Sugarcane |
| Dataset type | Synthetic, generated using project assumptions |
| Train/test split | 80:20, stratified (14,160 / 3,540 records) |
| Model inputs | 13 features |

**Dataset provenance:** The supplied CSV can be reproduced exactly from the project's original synthetic-data generator. Regional agricultural assumptions, rule-based crop labels and random variation are used to generate the records; they are not independent field observations or official historical measurements. The reported model scores measure performance on this simulated dataset.

<details>
<summary>Dataset features (16 columns)</summary>

| Feature | Description |
| --- | --- |
| `state` | State name |
| `district` | District name |
| `agro_climatic_zone` | Agro-climatic zone |
| `water_source` | Available water source |
| `start_month` | Starting month |
| `season` | Agricultural season |
| `land_acres` | Land size in acres |
| `soil_type` | Soil category |
| `estimated_rainfall_mm` | Estimated rainfall |
| `avg_temperature_c` | Average temperature |
| `avg_humidity_pct` | Average humidity |
| `irrigation_score` | Irrigation score |
| `soil_fertility_score` | Soil fertility score |
| `target_crop` | Target crop category |
| `crop_duration_days` | Estimated crop duration |
| `expected_yield_tons_per_acre` | Estimated yield per acre |

Crop duration and expected yield are excluded from the model inputs because the generator derives them from the target crop.

| Crop | Records |
| --- | ---: |
| Maize | 5,185 |
| Pulses | 4,530 |
| Paddy | 3,995 |
| Groundnut | 2,312 |
| Sugarcane | 1,228 |
| Cotton | 450 |

</details>

## Technologies used

Python • Google Colab • Pandas • NumPy • Scikit-learn • LightGBM • XGBoost • CatBoost • TensorFlow/Keras • Matplotlib • Seaborn • IPywidgets

## Methodology

```mermaid
flowchart TD
    A[Synthetic dataset preparation] --> B[Exploration and preprocessing]
    B --> C[Categorical encoding]
    C --> D[Stratified 80:20 split]
    D --> E[Train six models]
    E --> F[Calculate evaluation metrics]
    F --> G[Select best model]
    G --> H[Interactive crop recommendation]
```

The notebook handles missing values, converts numerical columns, encodes categorical features with LabelEncoder, trains the models and evaluates them on a stratified test split. The training and interactive prediction cell selects the highest weighted F1-score; the separate best-model analysis cell selects the highest accuracy. Random Forest ranks first by both in the reported run. The LSTM treats tabular features as steps rather than as measured time-series data.

## Models and reported results

The following scores are from the original project run. Precision, recall and F1-score use weighted averaging.

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **98.45%** | **98.49%** | **98.45%** | **98.43%** |
| CatBoost | 98.42% | 98.46% | 98.42% | 98.41% |
| XGBoost | 98.39% | 98.43% | 98.39% | 98.38% |
| LightGBM | 98.25% | 98.27% | 98.25% | 98.24% |
| Gradient Boosting | 98.22% | 98.25% | 98.22% | 98.21% |
| LSTM | 97.77% | 97.78% | 97.77% | 97.76% |

**Best model:** Random Forest Classifier. It achieved the highest accuracy and weighted F1-score in the reported run.

![Model accuracy comparison](Results/accuracy_comparison.png)

![Precision, recall and F1-score](Results/performance_metrics.png)

![Random Forest confusion matrix](Results/confusion_matrix.png)

Detailed results: [Model comparison CSV](Results/model_comparison.csv) · [Classification report](Results/classification_report.txt)

The stored comparison CSV is formatted as one row per model, and the stored classification report identifies the crop names instead of numeric class IDs. The original metric values and recorded images are unchanged.

**Interpretation:** These are performance results on a synthetic dataset with rule-derived crop labels. The same test split was used for model selection and reporting, so this is not independent external validation. The scores are not a guarantee of real-world crop suitability.

## Interactive crop prediction

Users provide five inputs: **state, district, month, water source and land size (acres)**.

The notebook derives season, agro-climatic zone, soil type, estimated rainfall, temperature, humidity, irrigation score and soil fertility score using lookup values from the synthetic dataset.

![Original crop prediction input and output](Screenshots/AgroML_Crop_Prediction.png)

*Original Colab demonstration from the reported project run, using the original notebook. Climate and fertility estimates use district-level medians, with fallback values from the dataset; the month determines the season, and water availability influences the estimated irrigation score. These are simulated estimates, not live environmental measurements.*

## Project screenshots

These images document the original notebook run.

| Stage | Screenshot |
| --- | --- |
| Dataset preview | [01_dataset_preview.png](Screenshots/01_dataset_preview.png) |
| Preprocessing | [02_data_preprocessing.png](Screenshots/02_data_preprocessing.png) |
| Model training | [03_model_training.png](Screenshots/03_model_training.png) |
| Model comparison | [04_model_comparison.png](Screenshots/04_model_comparison.png) |
| Best model | [05_best_model.png](Screenshots/05_best_model.png) |
| Confusion matrix | [06_confusion_matrix.png](Screenshots/06_confusion_matrix.png) |
| Crop prediction | [AgroML_Crop_Prediction.png](Screenshots/AgroML_Crop_Prediction.png) |

## How to run

### Google Colab (recommended)

1. Download or clone this repository and open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Upload notebook** and upload [CROP_PREDICTION_ML_PROJECT_SRUJANASREE (1).ipynb](notebooks/CROP_PREDICTION_ML_PROJECT_SRUJANASREE%20%281%29.ipynb).
3. Run the **first code cell** to install Pandas and NumPy and generate `crop_prediction_dataset_ap_telangana.csv` in the Colab session. The repository also includes the same generated CSV in `data/`. The second cell downloads the CSV if needed.
4. Run the **last code cell (cell 14)**, beginning with the installation commands. This cell loads the dataset, preprocesses it, trains all six models, calculates metrics and displays the crop prediction widgets.
5. Use the widgets to enter the state, district, month, water source and land size, then select **Predict Crop**.
6. After the last cell completes, run **cells 3–12 in order** to view dataset/preprocessing summaries, training results, model comparison, best-model selection, charts and the classification report.
7. Run **cell 13** to download the five generated result files as `AgroML_Results.zip`.

**Important:** The original notebook is preserved without edits. Run the cells in the order above rather than selecting **Run all** in a fresh session, because the analysis cells depend on variables created by the final training cell. The result-export cells use the interface of the reported tree-based winner; if LSTM is selected in a different run, those cells may need adaptation. New result files are saved in the current Colab working directory; the repository's `Results/` folder preserves the reported results.

The notebook installs its main ML packages in Colab. `requirements.txt` lists the additional Python dependencies for reference. The original notebook also uses Colab-specific download commands, so local Jupyter is not supported without adjustments. Library versions and hardware, especially the unseeded LSTM training, may affect rerun scores.

## Project folder structure

```text
AgroML-Crop-Recommendation/
├── data/
│   └── crop_prediction_dataset_ap_telangana.csv
├── docs & certificates/
│   ├── AgroML_Research_Paper.docx
│   ├── SRUJANA SREE_CRATE_PRESENTATION_CERTIFICATE_2026.jpeg
│   └── AgroML_CRATE_2026_Conference_Presentation.pptx
├── notebooks/
│   └── CROP_PREDICTION_ML_PROJECT_SRUJANASREE (1).ipynb
├── Screenshots/
│   ├── 01_dataset_preview.png
│   ├── 02_data_preprocessing.png
│   ├── 03_model_training.png
│   ├── 04_model_comparison.png
│   ├── 05_best_model.png
│   ├── 06_confusion_matrix.png
│   └── AgroML_Crop_Prediction.png
├── Results/
│   ├── model_comparison.csv
│   ├── accuracy_comparison.png
│   ├── performance_metrics.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── README.md
├── requirements.txt
└── .gitignore
```

## Research documents

- [AgroML research paper](docs%20%26%20certificates/AgroML_Research_Paper.docx)
- [CRATE-2026 presentation certificate](docs%20%26%20certificates/SRUJANA%20SREE_CRATE_PRESENTATION_CERTIFICATE_2026.jpeg)
- [CRATE-2026 conference presentation (PowerPoint)](docs%20%26%20certificates/AgroML_CRATE_2026_Conference_Presentation.pptx)

The supplied paper and certificate are included unchanged. The paper also lists Karamala Naveen among its authors; the project-team list above follows the supplied project description. Consult the original document for complete attribution.

**Research scope vs. implementation:** The paper discusses voting ensembles, SMOTE and explainable AI. The supplied executable notebook implements individual model comparison and best-model selection; it does not implement an explicit voting ensemble, SMOTE or SHAP/LIME. The repository does not claim those additional methods as implemented.

Before publicly sharing the research documents, confirm permission from the team, guide and relevant rights holders. The original paper contains author contact details. No open-source license has been assigned without the team's approval.

## Limitations and future scope

- Validate on independent, verified agricultural field data and broader regions.
- The original LSTM scaler is fitted before the train/test split; fit preprocessing only on training data in future experiments to avoid test-set information leakage.
- The widget derives estimated conditions and uses fallback values rather than independently measured soil and weather data.
- Include real-time weather and soil test information.
- Assess generalization across districts and seasons with independent validation.
- Explore ensemble voting, imbalance handling and explainability as separately tested experiments.
- Develop a web-based recommendation interface.

## Conclusion

AgroML demonstrates the use of machine learning for academic crop recommendation experiments. Random Forest was the highest-performing model in the original project evaluation, achieving 98.45% accuracy on the prepared synthetic dataset. Further field validation is necessary before the system can support practical agricultural decisions.

---

**AgroML – Crop Recommendation Using Machine Learning**  
Developed by Kandadi Srujana Sree and team | VEMU Institute of Technology | CRATE-2026
