# Gen Z social media behavior

**Naura Ivana Ramadani** · Intelligo ID · Data Science & AI Bootcamp

Which reasons for posting less often appear most frequently in a synthetic dataset, and how well can classifiers distinguish them? I explored 50,000 randomly selected records from a one-million-row dataset using Python.

[Explore the notebook](analysis.ipynb) · [View the project slides](presentation.pdf)

## What the sample shows

Low interest was the most common label (38.5%), followed by privacy concerns (27.2%), fear of judgment (19.8%) and burnout (14.5%). Together, low interest and privacy concerns accounted for about two-thirds of the sample. These proportions describe the synthetic data only.

![Bar chart of reasons for posting less often. Low interest 19,243, privacy concern 13,613, fear of judgment 9,892 and burnout 7,252.](posting-reasons.png)

## Data quality checks

| Check | Finding |
| --- | --- |
| Completeness | No missing values across the 13 columns in the sample |
| Duplicate records | No exact duplicate rows in the sample |
| Potential outliers | The interquartile range method flagged 186 daily screen time values and 35 posting probability values. These flags alone do not establish data errors. |

## Analysis and limitations

I created ten exploratory visualizations and compared six classifiers using a stratified split of 40,000 training records and 10,000 test records. The models included Decision Tree, Random Forest, AdaBoost, XGBoost, SVM and Gaussian Naive Bayes.

The original analysis produced perfect test accuracy for several classifiers. The data are synthetic and some predictors closely reflect the definitions of the labels. The original workflow also fitted the scaler on the full sample before splitting, allowing test-set information into preprocessing. The saved scores illustrate this bootcamp exercise and should not be used as estimates of real-world performance.

For a follow-up evaluation, split the raw data first, fit preprocessing only on the training set and check whether the labels can be reconstructed directly from the predictors.

## Running the notebook

The saved notebook outputs and slides can be viewed without the CSV. Running the analysis requires the original file, `genz_social_media_behavior.csv`, which is not distributed here. The sample uses a random seed of 42 and depends on the original row order.

1. Place the CSV alongside `analysis.ipynb`.
2. Open a terminal in that folder, preferably in a fresh Python environment.
3. Install the dependencies and launch JupyterLab.

```bash
python -m pip install -r requirements.txt
jupyter lab analysis.ipynb
```

Run the cells in order. The notebook writes charts and a processed CSV to the working directory. For Google Colab, open the notebook and upload the CSV to the runtime's working directory before running the data-loading cell.
