# Machine Learning Assignment 2

## a. Problem Statement
The objective of this assignment is to implement multiple classification models, evaluate them on a standard dataset, and build an interactive Streamlit web application to demonstrate the models' performance on unseen test data. The app is deployed on the Streamlit Community Cloud.

## b. Dataset Description
- **Name:** Breast Cancer Wisconsin (Diagnostic) Dataset
- **Source:** scikit-learn (originally from UCI Machine Learning Repository)
- **Features:** 30 continuous features computed from a digitized image of a fine needle aspirate (FNA) of a breast mass.
- **Instances:** 569 instances
- **Target:** Binary classification (Malignant or Benign)

## c. Github Repository Link
https://machine-learning-classification-app-wehkfvbru8prqnayc8tzss.streamlit.app/

## d. Models Used

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.9737 | 0.9974 | 0.9722 | 0.9859 | 0.9790 | 0.9439 |
| Decision Tree | 0.9474 | 0.9440 | 0.9577 | 0.9577 | 0.9577 | 0.8880 |
| kNN | 0.9474 | 0.9820 | 0.9577 | 0.9577 | 0.9577 | 0.8880 |
| Naive Bayes | 0.9649 | 0.9974 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| Random Forest (Ensemble) | 0.9649 | 0.9953 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |

## e. Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| Logistic Regression | Achieved the highest accuracy (97.37%) and MCC (0.9439) on the test data, showing robust linear separability in the scaled feature space. |
| Decision Tree | Demonstrated strong performance but was slightly prone to overfitting compared to others, resulting in the lowest AUC (0.9440). |
| kNN | Provided consistent baseline performance (94.74% accuracy) but is computationally heavier for prediction compared to parametric models. |
| Naive Bayes | Surpassed expectations with a 96.49% accuracy and tied for the highest AUC (0.9974), handling the continuous features exceptionally well. |
| Random Forest (Ensemble) | Matched Naive Bayes in accuracy and F1 score, providing a robust, non-linear ensemble baseline that is highly resistant to overfitting. |
| **Overall Winner for your dataset?** | **Logistic Regression** is the overall winner for this dataset, achieving the highest scores across almost all metrics, indicating the features are linearly well-separable. |

## Running Locally
1. Install requirements: `pip install -r requirements.txt`
2. Train models: `python model/train.py`
3. Run Streamlit app: `streamlit run app.py`
