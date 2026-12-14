# Gen Z social media behavior

**Naura Ivana Ramadani** · Intelligo ID · Data Science & AI Bootcamp

Why do several classifiers achieve perfect accuracy on this synthetic dataset? A check of all **1,000,000 records** shows that three ordered thresholds reproduce every label. This project explores what those scores tell us about the dataset and where the interpretation stops.

[Explore the executed notebook](analysis.ipynb) · [View the original bootcamp presentation](presentation.pdf)

## What the sample shows

Low interest and privacy concerns together account for 32,838 of 50,000 sampled records (65.7%). The chart describes the synthetic sample. It cannot establish why real people post less often.

![Reasons for posting less often, with low interest at 38.5%, privacy concern at 27.2%, fear of judgment at 19.8% and burnout at 14.5%.](posting-reasons.png)

## Data quality

| Check | Result |
| --- | --- |
| Full input | 1,000,000 rows and 13 columns |
| Completeness and duplicates | No missing values or exact duplicate rows in the full file |
| Sampling | 50,000 rows selected without replacement, random seed 42 |
| Potential outliers | The 1.5 × IQR rule flagged 188 screen time values and 46 posting probabilities in the sample. These observations were retained. |

## Model comparison

The revised workflow uses the 11 predictors from the original modeling code. It excludes the binary activity indicator and reserves 10,000 records for testing using a stratified split. Each pipeline learns its scaling parameters from the 40,000 training records only.

| Classifier | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Decision Tree | 100.00% | 1.0000 |
| Random Forest | 100.00% | 1.0000 |
| XGBoost | 100.00% | 1.0000 |
| SVM | 100.00% | 1.0000 |
| Gaussian Naive Bayes | 95.83% | 0.9631 |
| AdaBoost | 85.48% | 0.7104 |

### Checking the labels

To investigate the perfect scores, I checked the following rules in order against the full dataset. The first match determines the label.

| Order | Condition | Label |
| ---: | --- | --- |
| 1 | Privacy concern score ≥ 8 | Privacy Concern |
| 2 | Social anxiety score ≥ 8 | Fear of Judgment |
| 3 | Burnout level ≥ 8 | Burnout |
| 4 | All other records | Low Interest |

The rule matches 1,000,000 out of 1,000,000 labels. This retrospective check explains how a model can achieve perfect accuracy on this file. It does not reveal the original data generator or establish performance on independently collected data.

## Dataset and attribution

[Stable Space (@sharmajicoder)](https://www.kaggle.com/sharmajicoder) published [Why Gen-Z are not posting on social media](https://www.kaggle.com/datasets/sharmajicoder/why-gen-z-are-not-posting-on-social-media) on Kaggle. The dataset card describes the data as synthetic and lists the [MIT License](https://opensource.org/license/mit). This repository links to the source dataset. The raw data are available separately.

The [Inputs tab of Shreyash Gade’s Kaggle notebook](https://www.kaggle.com/code/shree0910/gen-z-social-media-analysis/input) links to version 1 of the same dataset. The file name, reported size, dimensions and first five displayed records match the CSV used for this project.

## Reproduce the analysis

You can view the saved charts and tables without downloading the data. To rerun the analysis, use Python 3.12. Download version 1 from the [Kaggle dataset page](https://www.kaggle.com/datasets/sharmajicoder/why-gen-z-are-not-posting-on-social-media) and extract the CSV from the downloaded archive.

1. Place either `genz_social_media_behavior.csv.gz` or `genz_social_media_behavior.csv` beside the notebook. The compressed file takes priority.
2. From that directory, use a fresh Python environment and run the commands below.
3. In JupyterLab, select **Restart Kernel and Run All Cells**. The notebook refreshes the chart in this README.

```bash
python -m pip install -r requirements.txt
jupyter lab analysis.ipynb
```

For Google Colab, upload the input file to the runtime working directory. The notebook uses the XGBoost Python API, tested with the CPU build of version 3.4.1.

Original CSV SHA-256  
`d99d33a1d8dd6face9b1d0bf454aec5f20d2976d35b5490631a61442005a89be`

### Version notes

The slides preserve the original bootcamp submission. The notebook, figures and numbers above come from a fresh run on the supplied file. A few sample counts differed from the earlier saved outputs despite the same sample size and seed. The cause could not be established. The revised workflow also moves scaling after the split and adds the label check. Use the notebook for current results.
