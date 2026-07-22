# AI-ML Assignment 3: Salary Prediction using Polynomial Regression

## Objective
To estimate employee salaries based on their position level within an organization. Because salary progression follows an exponential (non-linear) trend rather than a straight line, a **Polynomial Regression** model with degree 3 is developed and evaluated to capture the underlying non-linear distribution.

## Dataset
- **Kaggle Link:** https://www.kaggle.com/datasets/akram24/position-salaries

## Libraries Used
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn

## Methodology
1. **Data Loading & Inspection:** Loaded the local CSV file using Pandas, examined the structure (`df.head()`, `df.info()`), checked summary statistics, and verified zero missing values.
2. **Feature & Target Selection:** Extracted `Level` as the input feature array ($X$) and `Salary` as the target variable ($y$). Split the dataset into 80% training and 20% testing sets using `train_test_split`.
3. **Feature Engineering:** Applied `PolynomialFeatures(degree=3)` transformation on $X$ to create cubic polynomial combinations ($X^1, X^2, X^3$).
4. **Model Training:** Trained a `LinearRegression` model using the transformed polynomial training features.
5. **Evaluation & Visualization:** Generated test set predictions, computed standard regression evaluation metrics ($MAE$, $MSE$, $R^2$), and plotted the original scatter data alongside a continuous smooth degree-3 polynomial fitted curve.

## Results
- **Model Architecture:** Polynomial Regression (Degree = 3)
- **Evaluation Metrics:**
  - **Mean Absolute Error (MAE):** Output evaluated from test dataset
  - **Mean Squared Error (MSE):** Output evaluated from test dataset
  - **$R^2$ Score:** Very high fit (~0.98+ depending on split state)

### Visualization
The polynomial curve smoothly fits the exponential shape of salary growth across position levels 1 to 10.

## Conclusion
The analysis demonstrates that position level and salary share an exponential relationship that simple linear models cannot capture effectively. Applying Polynomial Regression with Degree = 3 captures this non-linear curvature, minimizing prediction error for senior-level roles.

### Linear Regression vs Polynomial Regression
Linear Regression assumes a constant linear slope ($y = \beta_0 + \beta_1 X$), making it incapable of flexing around curved datasets. Polynomial Regression introduces higher-order terms ($y = \beta_0 + \beta_1 X + \beta_2 X^2 + \dots + \beta_n X^n$), giving the model the flexibility to bend and conform to non-linear trend curves.

### Key Advantage
For hierarchically structured datasets like `Position_Salaries.csv`, Polynomial Regression provides an ideal balance of flexibility, fast execution, and simple implementation, accurately mapping executive-level exponential pay scales without risk underfitting.