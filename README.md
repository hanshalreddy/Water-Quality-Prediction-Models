
# Water Quality Prediction Model

## Group Members

- Shruti Sonavane (Section 5)
- Hanshal Chandrashekara Reddy (Section 6)

## Project Overview

Access to clean drinking water is an important environmental and public
health issue. The goal of our project is to use machine learning to
predict water potability and identify which water quality features
contribute most to these predictions.

We use two water quality datasets and compare the performance of four
machine learning models. We also investigate whether hyperparameter
tuning and feature engineering improve model performance.

## Research Question

How accurately can different machine learning models predict water
potability, and which water quality features contribute most to these
predictions?

## Datasets

### Dataset 1: Water Potability

- 3,276 water samples
- 9 input features
- Target variable: Potability
- 0 represents non-potable water
- 1 represents potable water

The features include pH, hardness, solids, chloramines, sulfate,
conductivity, organic carbon, trihalomethanes, and turbidity.

Source:
https://www.kaggle.com/datasets/adityakadiwal/water-potability

### Dataset 2: Water Quality

- 7,999 original water samples
- 20 input features
- Target variable: is_safe
- 0 represents unsafe water
- 1 represents safe water

The features include different chemical and biological properties
of water, such as ammonia, arsenic, bacteria, lead, and mercury.

Source:
https://www.kaggle.com/datasets/mssmartypants/water-quality

The two datasets are analyzed separately because they contain
different water quality measurements. Using both datasets allows
us to compare model performance across different sets of features.

## Machine Learning Models

The following models are implemented in this project:

- Majority-Class Baseline
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest

The majority-class baseline is used as a benchmark to determine
whether the machine learning models improve upon simply predicting
the most common class.

## Methodology

### Data Cleaning and Preprocessing

- Check for missing values.
- Check for and remove duplicate records.
- Remove records with invalid target values.
- Replace missing feature values using mean imputation.
- Standardize features for logistic regression and KNN.
- Split each dataset into 80% training data and 20% testing data.

Mean imputation and standardization are performed using pipelines
to prevent data leakage during training and cross-validation.

### Exploratory Data Analysis

We use the following visualizations and statistics to understand
our datasets:

- Summary statistics
- Class distribution graphs
- Missing value graphs
- Correlation heatmaps
- Feature distribution boxplots

### Model Training and Hyperparameter Tuning

Each machine learning model is trained using the training dataset.
We perform 5-fold cross-validation and use GridSearchCV to determine
the best hyperparameters for each model.

Balanced accuracy is used during cross-validation and hyperparameter
tuning because both datasets contain class imbalance.

We compare the performance of the default and tuned versions
of each model using the same testing dataset.

### Feature Engineering

For the first dataset, we create a feature representing the
absolute difference between the pH value and a neutral pH of 7.

For the second dataset, we apply logarithmic transformations
to selected concentration features.

We compare the performance of random forest using the original
features and the additional engineered features.

### Feature Importance

We analyze logistic regression coefficients and random forest
feature importance to determine which water quality features
contribute most to model predictions.

## Evaluation Metrics

We evaluate our models using:

- Accuracy
- Precision
- Recall
- F1-Score
- Balanced Accuracy
- Cross-validation scores
- Confusion matrices

These metrics allow us to compare model performance while
accounting for class imbalance and incorrect predictions.

## Project Structure

    Water-Quality-Prediction/
    |
    |-- data/
    |   |-- water_potability.csv
    |   |-- waterQuality1.csv
    |
    |-- preprocessing.py
    |-- eda.py
    |-- baseline.py
    |-- logistic_regression.py
    |-- knn.py
    |-- decision_tree.py
    |-- random_forest.py
    |-- evaluation.py
    |-- main.py
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

The results folder is automatically created when the program runs.

## File Descriptions

| File | Description |
|---|---|
| preprocessing.py | Data loading, cleaning, splitting, and feature engineering |
| eda.py | Exploratory data analysis and visualizations |
| baseline.py | Majority-class baseline model |
| logistic_regression.py | Logistic regression training, tuning, and coefficient analysis |
| knn.py | KNN training and hyperparameter tuning |
| decision_tree.py | Decision tree training and hyperparameter tuning |
| random_forest.py | Random forest training, tuning, feature importance, and feature engineering experiment |
| evaluation.py | Evaluation metrics, confusion matrices, and model comparison |
| main.py | Runs the complete project on both datasets |
| requirements.txt | Required Python libraries and versions |
| README.md | Project documentation and running instructions |
| .gitignore | Excludes unnecessary generated files from GitHub |

## Installation and Running Instructions

### Step 1: Install Required Software

Make sure the following software is installed:

- Python 3.12
- Visual Studio Code
- Git (if cloning the repository)

Python can be downloaded from:
https://www.python.org/downloads/

Visual Studio Code can be downloaded from:
https://code.visualstudio.com/

### Step 2: Download the Repository

Download the project from GitHub using Code > Download ZIP,
then extract the ZIP file.

Alternatively, clone the repository using Git:

```bash
git clone <repository-url>
```

Replace <repository-url> with the URL of our GitHub repository.

### Step 3: Open the Project in VS Code

1. Open Visual Studio Code.
2. Select File > Open Folder.
3. Select the Water-Quality-Prediction folder.
4. Select Terminal > New Terminal.

Make sure the terminal is inside the main project folder
where main.py and requirements.txt are located.

### Step 4: Check Python Installation

Run the following command:

```bash
python --version
```

On macOS, use the following command if python is not recognized:

```bash
python3 --version
```

Python 3.12 is recommended for this project.

### Step 5: Create a Virtual Environment

A virtual environment is recommended to keep the project's
Python libraries separate from other projects.

For Windows:

```bash
py -3.12 -m venv .venv
```

Activate the environment using PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

After activation, the terminal should display (.venv).

In VS Code, select the virtual environment as the Python
interpreter using Python: Select Interpreter in the
Command Palette.

### Step 6: Install Dependencies

Run the following command:

```bash
python -m pip install -r requirements.txt
```

This installs the required Python libraries:

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Step 7: Prepare the Datasets

Make sure both CSV files are located inside the data folder.

The filenames must match exactly:

    data/water_potability.csv
    data/waterQuality1.csv

If the datasets are not included in the repository, download
them using the Kaggle links provided above and place them
inside the data folder.

Do not change the column names inside either dataset.

### Step 8: Run the Project

Run the following command in the VS Code terminal:

```bash
python main.py
```

The main program automatically performs the following steps
for both datasets:

1. Load and clean the dataset.
2. Perform exploratory data analysis.
3. Split the dataset into training and testing sets.
4. Calculate the majority-class baseline.
5. Train all four machine learning models.
6. Perform cross-validation and hyperparameter tuning.
7. Evaluate the default and tuned models.
8. Perform feature importance analysis.
9. Conduct the feature engineering experiment.
10. Generate graphs and model comparison results.

The program may take several minutes to complete because
multiple models are trained during cross-validation and
hyperparameter tuning.

There is no need to run the individual Python files separately.

## Generated Results

After running main.py, the following folder structure
will be automatically created:

    results/
    |
    |-- dataset1/
    |   |-- class_distribution.png
    |   |-- missing_values.png
    |   |-- correlation.png
    |   |-- feature_distribution.png
    |   |-- logistic_coefficients.png
    |   |-- random_forest_importance.png
    |   |-- confusion_matrices.png
    |   |-- model_comparison.png
    |   |-- model_results.csv
    |
    |-- dataset2/
    |   |-- class_distribution.png
    |   |-- missing_values.png
    |   |-- correlation.png
    |   |-- feature_distribution.png
    |   |-- logistic_coefficients.png
    |   |-- random_forest_importance.png
    |   |-- confusion_matrices.png
    |   |-- model_comparison.png
    |   |-- model_results.csv
    |
    |-- combined_results.csv

The results folder contains visualizations and evaluation
results for both datasets.

The combined_results.csv file contains the model evaluation
results for both datasets in one table.

The terminal also displays summary statistics, evaluation
metrics, cross-validation scores, and the best hyperparameters.

## Troubleshooting

### ModuleNotFoundError

If a Python library is missing, run:

```bash
python -m pip install -r requirements.txt
```

Make sure VS Code is using the same Python interpreter
where the libraries were installed.

### FileNotFoundError

Make sure both CSV files are inside the data folder and
that their filenames match the required filenames exactly.

Also make sure the terminal is inside the main project folder.

### Python Command Not Recognized

Make sure Python is installed correctly.

On macOS or Linux, try using python3 instead of python.

### Graphs Are Not Displayed

The graphs are automatically saved as PNG files instead
of appearing in separate windows.

Open the results folder to view the generated graphs.

## Division of Work

### Shruti Sonavane

- Data loading and cleaning
- Exploratory data analysis
- Data preprocessing
- Feature standardization
- Logistic regression
- Logistic regression coefficient analysis
- K-nearest neighbors
- Cross-validation and hyperparameter tuning for her models
- Main program integration

### Hanshal Chandrashekara Reddy

- Majority-class baseline
- Decision tree
- Random forest
- Cross-validation and hyperparameter tuning for his models
- Random forest feature importance
- Feature engineering experiment
- Model evaluation
- Model comparison
- Project documentation

### Shared Responsibilities

- Reviewing and interpreting model results
- Testing the complete project
- GitHub collaboration
- Completing the final project report
- Recording the project presentation
- Reviewing the final submission

## Limitations

Both datasets contain class imbalance, which may affect model
performance.

The datasets contain different features and may have different
collection and labeling methods. Therefore, differences in
model performance may be influenced by the characteristics
of each dataset.

Feature importance and correlation do not necessarily establish
causation.

Our models are intended for educational and analytical purposes
and should not be used as a replacement for actual water
quality testing.

## References

- Water Potability Dataset:
  https://www.kaggle.com/datasets/adityakadiwal/water-potability

- Water Quality Dataset:
  https://www.kaggle.com/datasets/mssmartypants/water-quality

