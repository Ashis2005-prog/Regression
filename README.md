# Salary Prediction using Simple Linear Regression

Predicts an employee's salary from their years of experience, using a linear regression model built with scikit-learn.

**Live demo:** [Open the app](https://ashis2005-prog-regression-app-c0yi3l.streamlit.app/)

`salary = slope × years of experience + intercept`

## Project structure

```
Regression/
├── .github/                      # GitHub configuration
├── app.py                        # Application for deployment
├── linear_regression_model.pkl   # Trained model
├── simple_linear_regression.py   # Training and evaluation script
└── README.md
```

## Dataset

A CSV file with two columns:

| Column | Description |
|---|---|
| `YearsExperience` | Years of work experience (input) |
| `Salary` | Salary (value to predict) |

## What the training script does

1. Loads the dataset
2. Splits it into 80% training and 20% testing data (`random_state=0`)
3. Fits a linear regression model
4. Plots the results
5. Evaluates the model using R², MSE, RMSE and MAE
6. Calculates descriptive statistics
7. Saves the model as `linear_regression_model.pkl`

## Getting started

Clone the repository:

```bash
git clone https://github.com/Ashis2005-prog/Regression.git
cd Regression
```

Install the libraries:

```bash
pip install numpy pandas scikit-learn matplotlib scipy streamlit
```

## Run the app

```bash
streamlit run app.py
```

## Train the model

The dataset is not included in this repository. In `simple_linear_regression.py`, change the `pd.read_csv(...)` path to where your CSV file is, then run:

```bash
python simple_linear_regression.py
```

## Use the saved model

```python
import pickle

with open("linear_regression_model.pkl", "rb") as file:
    model = pickle.load(file)

print(model.predict([[5]]))  # Predicted salary for 5 years of experience
```

Only load pickle files from a source you trust.

## Technologies

Python, NumPy, pandas, Matplotlib, SciPy, scikit-learn
