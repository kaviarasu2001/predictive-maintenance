# Predictive Maintenance: Machine Failure Prediction

Predicts machine failure from sensor readings (air and process temperature, rotational speed, torque, tool wear) and serves the prediction in a Streamlit app.

**Live demo:**[ YOUR-LIVE-LINK](https://predictive-maintenance-uvh8m2j2qznx3ehczyfns7.streamlit.app/)

## Dataset
UCI AI4I 2020 Predictive Maintenance: 10,000 rows, about 3.4% failures. **This dataset is synthetic**, so results show the modelling approach and may not transfer to real machines. The failure-cause columns (TWF, HDF, PWF, OSF, RNF) were excluded to avoid target leakage.

## Approach
1. Stratified 80/20 split (8,000 train / 2,000 test, about 68 failures in the test set).
2. Accuracy is misleading here: always predicting "no failure" is about 96.6% accurate and catches nothing. Models were judged on precision, recall, F1, and PR-AUC.
3. Engineered physically motivated features: Power (torque x angular speed), Temp diff (process minus air temperature), and Wear x Torque.
4. Compared Logistic Regression, Random Forest, and Gradient Boosting with 5-fold stratified cross-validation, with and without the engineered features.
5. Chose the decision threshold (0.435) from out-of-fold predictions on the training data only, then evaluated once on the untouched test set.

## Results

Cross-validation on training data (mean over 5 folds):

| Model | Features | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | original | 0.137 | 0.804 | 0.235 | 0.441 |
| Logistic Regression | + engineered | 0.162 | 0.841 | 0.271 | 0.459 |
| Random Forest | original | 0.924 | 0.425 | 0.579 | 0.761 |
| Random Forest | + engineered | 0.980 | 0.756 | 0.853 | 0.892 |
| Gradient Boosting | original | 0.854 | 0.639 | 0.727 | 0.807 |
| Gradient Boosting | + engineered | 0.948 | 0.786 | 0.859 | 0.884 |

Final model (Gradient Boosting, engineered features, threshold 0.435) on the held-out test set:

| Precision | Recall | F1 | PR-AUC |
|---|---|---|---|
| 0.949 | 0.824 | 0.882 | 0.905 |

Confusion matrix: 1,929 true

![Low risk](demo_low_risk.png)
![High risk](demo_high_risk.png)
