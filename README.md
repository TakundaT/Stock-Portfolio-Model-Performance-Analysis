# Stock Portfolio Performance — ML Analysis
**Datasci 3ML3 | McMaster University | April 2026**

A comparative machine learning study predicting stock portfolio annual return from fundamental financial features. Three models of increasing complexity are compared to determine whether added complexity pays off on a small tabular dataset.

---

## Research Question
At what point does model complexity pay off for predicting stock portfolio performance on tabular financial data?

---

## Dataset
**Source:** [UCI Machine Learning Repository — Stock Portfolio Performance](https://archive.ics.uci.edu/dataset/390/stock+portfolio+performance)

- 63 portfolio instances
- 6 input features: Large B/P, Large ROE, Large S/P, Large Return Rate (last quarter), Large Market Value, Small Systematic Risk
- Target: Annual Return

---

## Models
| Model | Implementation | Test R² |
|---|---|---|
| Linear Regression | From scratch (batch gradient descent) | 0.6996 |
| Random Forest | scikit-learn | 0.4710 |
| Neural Network (MLP) | TensorFlow / Keras | −0.2975 |

Linear regression outperformed both nonlinear models, consistent with the general finding that simpler models generalize better on small tabular datasets.

---

## Key Finding
A data leakage issue was identified and corrected during development. The initial notebook used positional column indexing (`df.columns[:-2]`) which inadvertently included target-correlated output columns as features, inflating linear regression R² to 0.9994. After fixing the feature selection to use only the six intended stock-characteristic inputs, all results became meaningful.

---

## Project Structure
```
Final Project/
│
├── Stock_Portfolio_ML_Project.ipynb   # Main notebook
├── Final_Project_Writeup.pdf          # LaTeX writeup (compiled)
├── Final_Project_Writeup.tex          # LaTeX source
├── stock_portfolio.xlsx               # Dataset (downloaded on first run)
└── Images/                            # Output plots
    ├── eda_target_distributions.png
    ├── eda_correlation_heatmap.png
    ├── eda_feature_correlations.png
    ├── linear_gd_convergence.png
    ├── rf_feature_importances.png
    ├── mlp_training_history.png
    ├── model_comparison_scatter.png
    ├── model_comparison_r2.png
    └── model_residuals.png
```

---

## Setup & Running

**1. Create and activate virtual environment**
```bash
python -m venv final
final\Scripts\activate        # Windows
source final/bin/activate     # Mac/Linux
```

**2. Install dependencies**
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow openpyxl jupyter
```

**3. Launch notebook**
```bash
python -m jupyter notebook Stock_Portfolio_ML_Project.ipynb
```

The dataset downloads automatically from UCI on first run.

---

## Dependencies
- Python 3.10+
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- TensorFlow / Keras
- openpyxl
- Jupyter

---

## References
- Watt, J., Borhani, R., & Katsaggelos, A. K. (2020). *Machine Learning Refined* (2nd ed.). Cambridge University Press. https://github.com/neonwatty/machine-learning-refined
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Abadi, M., et al. (2015). *TensorFlow: Large-scale machine learning on heterogeneous systems* [Software]. https://www.tensorflow.org
- Tsai, C.-F., & Hsiao, Y.-C. (2010). *Stock portfolio performance dataset* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/390/stock+portfolio+performance
