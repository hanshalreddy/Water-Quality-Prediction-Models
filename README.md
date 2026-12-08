
# Water Quality Prediction Models

## Group Members

- Shruti Sonavane (Section 5)
- Hanshal Chandrashekara Reddy (Section 6)

## Project Overview

Access to clean drinking water is an important environmental and public health issue. The goal of our project is to use machine learning to predict water potability and identify which water quality features contribute most to these predictions.

We use two water quality datasets and compare the performance of four machine learning models. We also investigate whether hyperparameter tuning and feature engineering improve model performance.

## Research Question

How accurately can different machine learning models predict water potability, and which water quality features contribute most to these predictions?

## Datasets

### Dataset 1: Water Potability

- 3,276 water samples
- 9 input features
- Target variable: Potability
- 0 represents non-potable water
- 1 represents potable water

The features include pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes, and turbidity.

Dataset source:
https://www.kaggle.com/datasets/adityakadiwal/water-potability

### Dataset 2: Water Quality

- 7,999 original water samples
- 7,996 samples after removing invalid target values
- 20 input features
- Target variable: is_safe
- 0 represents unsafe water
- 1 represents safe water

The features include different chemical and biological properties of water, such as ammonia, arsenic, bacteria, viruses, lead, and mercury.

Dataset source:
https://www.kaggle.com/datasets/mssmartypants/water-quality

The two datasets are analyzed separately because they contain different water quality measurements. Using both datasets allows us to compare model performance across different sets of features.

## Machine Learning Models

The following models are implemented in this project:

- Majority-Class Baseline
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest

The majority-class baseline is used as a benchmark to determine whether the machine learning models perform better than simply predicting the most common class.

## Methodology

### Data Cleaning and Preprocessing

- Check for missing values.
- Check for and remove duplicate records.
- Remove records with invalid target values.
- Replace missing feature values using mean imputation.
- Standardize features for logistic regression and KNN.
- Perform a stratified 80/20 training and testing split.
- Use a random state of 42 for reproducibility.

Mean imputation and standardization are performed inside pipelines to prevent data leakage during training and cross-validation.

### Exploratory Data Analysis

We use the following statistics and visualizations to understand our datasets:

- Summary statistics
- Class distribution graphs
- Missing value graphs
- Correlation heatmaps
- Feature distribution boxplots

These help us identify missing data, class imbalance, relationships between water quality features, and differences between potable and non-potable samples.

### Model Training and Hyperparameter Tuning

Each machine learning model is trained using the training dataset.

We perform 5-fold cross-validation and use GridSearchCV to select the best hyperparameters for each of the four machine learning models.

Balanced accuracy is used during cross-validation and hyperparameter tuning because both datasets contain class imbalance.

We compare the performance of the default and tuned versions of each model using the same held-out testing dataset.

### Feature Engineering

For the first dataset, we create an additional feature representing the absolute difference between the pH value and a neutral pH of 7.

For the second dataset, we apply logarithmic transformations to ammonia, arsenic, and cadmium concentrations.

We compare random forest performance using the original features and the additional engineered features while keeping the selected hyperparameters the same.

### Feature Importance

We analyze the coefficients of the default logistic regression model and the feature importance values of the tuned random forest model to identify which water quality features influence model predictions.

## Evaluation Metrics

We evaluate our models using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Balanced Accuracy
- Mean cross-validation balanced accuracy
- Confusion matrices

These metrics allow us to compare model performance while accounting for class imbalance and incorrect predictions.

Precision, recall, and F1-score are calculated using potable or safe water as the positive class.

## Project Structure

```text
Water-Quality-Prediction-Models/
├── data/
│   ├── water_potability.csv
│   └── waterQuality1.csv
├── preprocessing.py
├── eda.py
├── baseline.py
├── logistic_regression.py
├── knn.py
├── decision_tree.py
├── random_forest.py
├── evaluation.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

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
| .gitignore | Excludes virtual environments and generated files from GitHub |

## Installation and Running Instructions

### Step 1: Install Required Software

Make sure the following software is installed:

- Python 3.11 or 3.12
- Visual Studio Code (recommended)
- Git (optional if downloading the project as a ZIP file)

Download links:

- Python: https://www.python.org/downloads/
- Visual Studio Code: https://code.visualstudio.com/
- Git: https://git-scm.com/downloads

Python 3.12 was used for the verified end-to-end test of the project.

### Step 2: Download the Repository

Clone the GitHub repository using the following commands:

```bash
git clone https://github.com/hanshalreddy/Water-Quality-Prediction-Models.git
cd Water-Quality-Prediction-Models
```

Alternatively, download the project directly from GitHub:

1. Visit https://github.com/hanshalreddy/Water-Quality-Prediction-Models
2. Click the green Code button.
3. Select Download ZIP.
4. Extract the downloaded ZIP file.

### Step 3: Open the Project in VS Code

1. Open Visual Studio Code.
2. Select File > Open Folder.
3. Select the downloaded or cloned project folder.
4. Select Terminal > New Terminal.

Make sure the terminal is inside the main project folder containing main.py and requirements.txt.

### Step 4: Verify the Datasets

Make sure both datasets are located inside the data folder.

```text
data/
├── water_potability.csv
└── waterQuality1.csv
```

If the datasets are missing, download them using the Kaggle links provided in the Datasets section and place them inside the data folder.

Make sure the filenames and column names match the original datasets.

### Step 5: Run the Project on Windows

Open the PowerShell terminal in VS Code.

Check the installed Python version:

```powershell
py --version
```

Check which Python versions are available:

```powershell
py -0p
```

Create a virtual environment using Python 3.11:

```powershell
py -3.11 -m venv .venv
```

If using Python 3.12 instead, run:

```powershell
py -3.12 -m venv .venv
```

Only one virtual environment needs to be created.

Verify that the virtual environment was created successfully:

```powershell
Test-Path ".venv\Scripts\python.exe"
```

The command should return True.

Install the required libraries:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

After the installation finishes, run the entire project:

```powershell
.\.venv\Scripts\python.exe main.py
```

The virtual environment does not need to be manually activated when using these commands.

### Step 6: Run the Project on macOS

Open the terminal in VS Code.

Check the installed Python version:

```bash
python3 --version
```

Create a virtual environment using Python 3.11:

```bash
python3.11 -m venv .venv
```

If using Python 3.12 instead, run:

```bash
python3.12 -m venv .venv
```

Only one virtual environment needs to be created.

If python3 already points to Python 3.11 or 3.12, the following command can also be used:

```bash
python3 -m venv .venv
```

Install the required libraries:

```bash
./.venv/bin/python -m pip install -r requirements.txt
```

After the installation finishes, run the entire project:

```bash
./.venv/bin/python main.py
```

The virtual environment does not need to be manually activated when using these commands.

## Required Python Libraries

The project uses the following Python libraries:

| Library | Version |
|---|---|
| Pandas | 2.2.3 |
| NumPy | 2.3.5 |
| Matplotlib | 3.10.8 |
| Seaborn | 0.13.2 |
| Scikit-learn | 1.8.0 |

All required libraries are listed in requirements.txt and are installed automatically when running the installation command.

## Program Execution

The main.py file automatically performs the following steps for both datasets:

1. Load and clean the datasets.
2. Perform exploratory data analysis.
3. Split each dataset into training and testing sets.
4. Calculate the majority-class baseline.
5. Train the four machine learning models.
6. Perform 5-fold cross-validation.
7. Perform hyperparameter tuning.
8. Evaluate default and tuned models.
9. Perform feature importance analysis.
10. Conduct the feature engineering experiment.
11. Generate model comparison graphs and results.

The program may take several minutes to complete, particularly during random forest hyperparameter tuning.

There is no need to run the individual Python files separately.

When the program finishes successfully, the terminal will display:

```text
Project completed successfully.
```

## Generated Results

The results folder is automatically created during program execution.

```text
results/
├── dataset1/
│   ├── class_distribution.png
│   ├── missing_values.png
│   ├── correlation.png
│   ├── feature_distribution.png
│   ├── logistic_coefficients.png
│   ├── random_forest_importance.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── model_results.csv
├── dataset2/
│   ├── class_distribution.png
│   ├── missing_values.png
│   ├── correlation.png
│   ├── feature_distribution.png
│   ├── logistic_coefficients.png
│   ├── random_forest_importance.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── model_results.csv
└── combined_results.csv
```

### Output Descriptions

| Output File | Description |
|---|---|
| class_distribution.png | Distribution of potable and non-potable samples |
| missing_values.png | Number of missing values for each feature |
| correlation.png | Correlations between water quality features |
| feature_distribution.png | Distribution of the feature with the strongest absolute correlation to the target |
| logistic_coefficients.png | Default logistic regression coefficients |
| random_forest_importance.png | Tuned random forest feature importance |
| confusion_matrices.png | Prediction errors for the four tuned models |
| model_comparison.png | Comparison of accuracy, balanced accuracy, and F1-score |
| model_results.csv | Evaluation metrics for an individual dataset |
| combined_results.csv | Evaluation metrics for both datasets |

The graphs can be opened directly in VS Code or the computer's file explorer.

The terminal also displays summary statistics, evaluation metrics, cross-validation scores, and the best hyperparameters selected for each model.

## Running the Project Again

The virtual environment and required libraries only need to be set up once.

To run the project again, open the project folder and use the appropriate command.

Windows:

```powershell
.\.venv\Scripts\python.exe main.py
```

macOS:

```bash
./.venv/bin/python main.py
```

The results will be regenerated each time the program runs.

## Troubleshooting

### Git Is Not Recognized

Make sure Git is installed on your computer.

Download Git from:

https://git-scm.com/downloads

Restart VS Code after installing Git.

Alternatively, download the repository as a ZIP file from GitHub.

### Python Is Not Recognized

Make sure Python is installed correctly and restart VS Code after installation.

On Windows, try:

```powershell
py --version
```

On macOS, try:

```bash
python3 --version
```

### Virtual Environment Is Not Recognized

Make sure the virtual environment was successfully created before installing the dependencies or running the project.

On Windows, verify it using:

```powershell
Test-Path ".venv\Scripts\python.exe"
```

On macOS, verify it using:

```bash
ls .venv/bin/python
```

If the executable does not exist, repeat the virtual environment creation step using an installed Python version.

### ModuleNotFoundError

This error usually means that a required Python library has not been installed.

On Windows, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS, run:

```bash
./.venv/bin/python -m pip install -r requirements.txt
```

Make sure that the same Python environment is used to install the libraries and run the project.

### FileNotFoundError

Make sure both CSV files are located in the data folder and their filenames match the filenames specified in main.py.

Also make sure the terminal is inside the main project directory.

### Graphs Are Not Displayed

The graphs are saved automatically as PNG files inside the results folder rather than displayed in separate windows.

### Program Takes a Long Time to Run

This is normal because cross-validation and hyperparameter tuning require training multiple configurations of each machine learning model.

Allow the program to finish before closing the terminal.

## Division of Work

### Shruti Sonavane

- Data loading and cleaning
- Exploratory data analysis
- Data preprocessing
- Mean imputation and feature standardization
- Logistic regression
- Logistic regression coefficient analysis
- K-nearest neighbors
- Cross-validation and hyperparameter tuning for logistic regression and KNN
- Main program integration
- Dependency setup

### Hanshal Chandrashekara Reddy

- Majority-class baseline
- Decision tree
- Random forest
- Cross-validation and hyperparameter tuning for decision tree and random forest
- Random forest feature importance analysis
- Feature engineering experiment
- Model evaluation
- Model comparison
- Project documentation and README

### Shared Responsibilities

- Reviewing and interpreting model results
- Testing the complete project
- GitHub collaboration
- Completing the final project report
- Recording the project presentation
- Reviewing the final submission

## Limitations

Both datasets contain class imbalance, which may affect model performance and cause models to favor the majority class.

The datasets contain different features and may have different collection and labeling methods. Therefore, differences in model performance may be influenced by the characteristics of each dataset.

Hyperparameter tuning and feature engineering do not necessarily improve model performance.

Cross-validation scores used for hyperparameter selection should not be treated as independent estimates of model performance.

Feature importance and correlation do not establish causation.

The models are intended for educational and analytical purposes and should not be used as a replacement for actual water quality testing.

## References

- Water Potability Dataset:
  https://www.kaggle.com/datasets/adityakadiwal/water-potability

- Water Quality Dataset:
  https://www.kaggle.com/datasets/mssmartypants/water-quality

- Scikit-learn Documentation:
  https://scikit-learn.org/

- Pandas Documentation:
  https://pandas.pydata.org/docs/

- NumPy Documentation:
  https://numpy.org/doc/

- Matplotlib Documentation:
  https://matplotlib.org/stable/

- Seaborn Documentation:
  https://seaborn.pydata.org/
