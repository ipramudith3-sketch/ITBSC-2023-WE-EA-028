# Student early warning

INTE 41043 · ITBSC-2023-WE-EA-028

**[Open the live Streamlit app](https://itbsc-2023-we-ea-028-2fim3likevmatdd4mgatty.streamlit.app/)**

[Open the notebook in Colab](https://colab.research.google.com/github/ipramudith3-sketch/ITBSC-2023-WE-EA-028/blob/main/INTE41043_ITBSC-2023-WE-EA-028.ipynb)

The app runs on Streamlit Community Cloud from `app.py` on the `main` branch. The original CSV is only needed for retraining. Python 3.14 uses pandas 2.3.3, while the training environment used Python 3.12 and pandas 2.2.3. Both use scikit-learn 1.8.0.

This teaching app estimates the probability of passing the final exam using ten inputs from a synthetic dataset. The predictions are intended for practice and do not determine actual grades.

## Method

After removing 15 duplicate rows and excluding student_id, the stratified 80/20 split (random_state=42) produced 960 training rows and 240 test rows. A single pipeline fits median imputation and standard scaling for numeric features, most-frequent imputation and one-hot encoding for categorical features, and logistic regression. Pass is 1 and Fail is 0.

## Test results

| Metric | Score |
|---|---:|
| Accuracy | 0.7958 (79.58%) |
| F1 (Pass) | 0.8620 |
| ROC-AUC | 0.8523 |

| Actual outcome | Predicted Fail | Predicted Pass |
|---|---:|---:|
| Fail | 38 | 34 |
| Pass | 15 | 153 |

The model missed 34 of 72 students who failed. A Pass prediction alone should never be used to rule out a need for support.

## Reproduce

Open the notebook in Google Colab, upload the supplied student_results.csv and run the cells in order. Enter T1, T2 and T3 in Step 5. Use the exported pipeline together with the matching requirements file.

To run locally with Python 3.12, install the packages with `python -m pip install -r requirements.txt` and start the app with `python -m streamlit run app.py`. Load only a model file from a trusted source.

## ChatGPT use

- Prompt (summarised) — Guide me step by step through the practical, from preparing the student data and training a classifier in Colab to building, deploying and checking the Streamlit app.
- Assistance and checks — ChatGPT generated the notebook and app code and adapted them to the supplied CSV. The notebook checks the ten features, compares the dropdown categories with the dataset, and verifies that reloading the saved pipeline preserves predictions.
- Follow-up prompt (summarised) — Deploy the project and check the remaining work.
- Deployment checks — ChatGPT updated the pandas dependency for Python 3.14. Two synthetic examples returned Pass (92.50% probability of passing) and Fail (19.48% probability of passing) in both the live app and the notebook. These checks were separate from the exam cases T1–T3.
