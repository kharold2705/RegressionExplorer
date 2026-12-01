# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 13:11:41 2026

@author: kharo
"""

#Start by importing the packages that we will use.
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

#set page settings
st.set_page_config(page_title="Regression Explorer", layout="centered")
st.title("Regression Explorer")
st.write("Upload a CSV to begin your analysis.")

#Add a file picker button
file = st.file_uploader("Choose a CSV file", type="csv")
if file is None:
    st.info("Upload a dataset.")
    st.stop()
#reads csv file from the uploaded file
data = pd.read_csv(file)
#Add subhead
st.subheader("Data overview")
#Display text
st.write("Dimensions (rows, columns):", data.shape)
#display the first 10 rows in a streamlit dataframe
st.dataframe(data.head(10))
st.write("Column types:")
st.dataframe(data.dtypes.astype(str))
st.write("Summary statistics:")
st.dataframe(data.describe(include="all").T)
st.write("Missing values:")
st.dataframe(data.isna().sum())

#List of all numeric columns
numeric = data.select_dtypes(include=np.number).columns.tolist()
#Check if there are no numeric columns
if not numeric:
    st.error("No numeric response variable found.")
    st.stop()

#Drop down for user to select a response variable
response = st.selectbox("Response variable", numeric)
#List of candidate predictors, excluding the response variable
candidates = [c for c in data.columns if c != response]
#Drop down for the user to select multiple predictors
predictors = st.multiselect("Predictor variables", candidates)
#Identify predictors that are not numeric
default_cats = [c for c in predictors if c not in numeric]
#User can select which predictors should be treated as categorical
categorical = st.multiselect(
    "Treat selected predictors as categorical",
    predictors, default=default_cats
)
#Identify predictors that are not categorized as categorical
quantitative = [c for c in predictors if c not in categorical]
#Display quantitative and categorical predictors
st.write("Quantitative:", quantitative)
st.write("Categorical:", categorical)

st.subheader("Explore the data")
#Select plot type
plot_type = st.radio("Plot type", ["Histogram", "Boxplot", "Scatterplot"])
#Select variable to plot
plot_col = st.selectbox("Numeric variable", numeric, key="plot_col")


#User can customize the number of histogram bins
if plot_type == "Histogram":
    bins = st.slider("Number of bins", min_value=5, max_value=50, value=20)


fig, ax = plt.subplots()
if plot_type == "Histogram":
    ax.hist(data[plot_col].dropna(), bins=bins, edgecolor="black")
elif plot_type == "Boxplot":
    ax.boxplot(data[plot_col].dropna())
else:
    ax.scatter(data[plot_col], data[response], alpha=0.5)
    ax.set_ylabel(response)
ax.set_xlabel(plot_col)
ax.set_title(f"{plot_type}: {plot_col}")
st.pyplot(fig)
plt.close(fig)

st.subheader("Linear regression")
fit_vars = st.multiselect("Numeric model predictors", quantitative)
if st.button("Fit regression"):
    if not fit_vars:
        st.warning("Select at least one numeric predictor.")
    else:
        clean = data[[response] + fit_vars].dropna()
        X = clean[fit_vars]
        y = clean[response]
        model = LinearRegression().fit(X, y)
        predicted = model.predict(X)
        residuals = y.to_numpy() - predicted
        n, p = X.shape
        rss = np.sum(residuals**2)
        if n <= p + 1:
            st.error("Insufficient residual degrees of freedom.")
        else:
            st.session_state["fit"] = dict(
                model=model, X=X, y=y, predicted=predicted,
                residuals=residuals, rss=rss,
                rse=np.sqrt(rss/(n-p-1)),
                r2=r2_score(y, predicted)
            )
if "fit" in st.session_state:
    r = st.session_state["fit"]
    st.write("R-squared:", round(r["r2"], 4))
    st.write("RSS:", round(r["rss"], 2))
    st.write("RSE:", round(r["rse"], 2))
    st.write("Intercept:", r["model"].intercept_)
    st.dataframe(pd.DataFrame({
        "Predictor": r["X"].columns,
        "Coefficient": r["model"].coef_
    }))


st.subheader("Polynomial experiment")
if quantitative:
    poly_var = st.selectbox("Polynomial variable", quantitative)
    degree = st.slider("Degree", 1, 5, 2)
    sub = data[[response, poly_var]].dropna()
    X0 = sub[[poly_var]]
    y0 = sub[response]
    transformer = PolynomialFeatures(degree=degree, include_bias=False)
    Xp = transformer.fit_transform(X0)
    poly_model = LinearRegression().fit(Xp, y0)
    #Calculate predicted values and residuals for the polynomial model
    poly_predicted = poly_model.predict(Xp)
    poly_residuals = y0.to_numpy() - poly_predicted
    # Display the polynomial regression coefficients
    st.write("Intercept:", poly_model.intercept_)

    coefficient_table = pd.DataFrame({
        "Term": transformer.get_feature_names_out(),
        "Coefficient": poly_model.coef_
    })
    
    st.dataframe(coefficient_table)
    st.write("Training R-squared:", round(poly_model.score(Xp, y0), 4))
    st.write("Terms:", transformer.get_feature_names_out())
    grid = pd.DataFrame({
        poly_var: np.linspace(X0[poly_var].min(),
                             X0[poly_var].max(), 200)
    })
    fig, ax = plt.subplots()
    ax.scatter(X0[poly_var], y0, alpha=0.3)
    ax.plot(grid[poly_var], poly_model.predict(
        transformer.transform(grid)), color="black")
    ax.set(xlabel=poly_var, ylabel=response, title=f"Degree {degree}")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Interaction experiment")
if len(quantitative) >= 2:
    x1 = st.selectbox("First variable", quantitative, key="x1")
    x2 = st.selectbox("Second variable",
                      [x for x in quantitative if x != x1], key="x2")
    if st.button("Compare interaction"):
        sub = data[[response, x1, x2]].dropna().copy()
        sub[f"{x1} * {x2}"] = sub[x1] * sub[x2]
        y = sub[response]
        reduced = sub[[x1, x2]]
        full = sub[[x1, x2, f"{x1} * {x2}"]]
        m0 = LinearRegression().fit(reduced, y)
        m1 = LinearRegression().fit(full, y)
        #Save interaction model for hypothesis testing
        st.session_state["interaction_fit"] = dict(
            model=m1, X=full, y=y,
            response=response, x1=x1, x2=x2
        )
        st.write("Additive R-squared:", m0.score(reduced, y))
        st.write("Interaction R-squared:", m1.score(full, y))
        st.dataframe(pd.DataFrame({
            "Term": full.columns, "Coefficient": m1.coef_
        }))


st.subheader("Residual diagnostics")
#Select which model to display residuals for
models = []
if "fit" in st.session_state:
    models.append("Linear regression")
if quantitative:
    models.append("Polynomial regression")
if "interaction_fit" in st.session_state:
    models.append("Interaction regression")

if models:
    selected_model = st.selectbox("Select model", models)
    if selected_model == "Linear regression":
        r = st.session_state["fit"]
    elif selected_model == "Polynomial regression":
        r = {
            "predicted": poly_model.predict(Xp),
            "residuals": y0.to_numpy() - poly_model.predict(Xp)
        }
    else:
        result = st.session_state["interaction_fit"]
        predicted = result["model"].predict(result["X"])
        r = {
            "predicted": predicted,
            "residuals": result["y"].to_numpy() - predicted
        }

    c1, c2 = st.columns(2)
    fig1, ax1 = plt.subplots()
    ax1.scatter(r["predicted"], r["residuals"], alpha=0.5)
    ax1.axhline(0, color="black", linestyle="--")
    ax1.set(xlabel="Fitted", ylabel="Residual",
            title="Residuals versus fitted")
    c1.pyplot(fig1)
    plt.close(fig1)
    fig2, ax2 = plt.subplots()
    ax2.hist(r["residuals"], bins=20, edgecolor="black")
    ax2.set(title="Residual distribution", xlabel="Residual")
    c2.pyplot(fig2)
    plt.close(fig2)
    
st.subheader("Categorical encoding")
if categorical and st.checkbox("Show dummy-variable preview"):
    raw = data[categorical].dropna().astype(str)
    enc = OneHotEncoder(drop="first", sparse_output=False)
    values = enc.fit_transform(raw)
    names = enc.get_feature_names_out(categorical)
    st.dataframe(pd.DataFrame(values, columns=names).head())
    for name, levels in zip(categorical, enc.categories_):
        st.write(f"{name}: reference category = {levels[0]}")

        
#hypothesis testing
st.subheader("Coefficient Hypothesis Testing")
#Select which regression model to test
test_model = st.selectbox(
    "Select model for hypothesis testing",
    ["Linear regression", "Polynomial regression", "Interaction regression"]
)
if test_model == "Linear regression" and "fit" not in st.session_state:
    st.info("Fit a quantitative regression model first.")
elif test_model == "Polynomial regression" and not quantitative:
    st.info("Select a quantitative predictor first.")
elif test_model == "Interaction regression" and "interaction_fit" not in st.session_state:
    st.info("Fit an interaction regression model first.")
else:
    #Retrieve the selected regression model
    if test_model == "Linear regression":
        result = st.session_state["fit"]
        X = result["X"]
        y = result["y"]
        model = result["model"]
    elif test_model == "Polynomial regression":
        X = pd.DataFrame(
            Xp,
            columns=transformer.get_feature_names_out()
        )
        y = y0
        model = poly_model
    else:
        result = st.session_state["interaction_fit"]
        X = result["X"]
        y = result["y"]
        model = result["model"]
    # Let the user select a significance level
    alpha = st.selectbox(
        "Significance level (alpha)",
        [0.01, 0.05, 0.10],
        index=1
    )
    # Run the tests only when the button is pressed
    if st.button("Test coefficients"):
        # Number of observations and predictors
        n, p = X.shape
        # Residual degrees of freedom
        df = n - p - 1
        # Construct design matrix including intercept
        X_design = np.column_stack([
            np.ones(n),
            X.to_numpy(dtype=float)
        ])

        # Check degrees of freedom and matrix rank
        if n <= p + 1:
            st.error(
                "Insufficient observations for coefficient tests."
            )
        elif np.linalg.matrix_rank(X_design) < p + 1:
            st.error(
                "The design matrix does not have full column rank. "
                "Check for redundant or perfectly correlated predictors."
            )
        elif not np.isfinite(X_design).all():
            st.error("The predictor matrix contains invalid values.")
        else:
            # STEP 1: Obtain residuals and RSS
            predictions = model.predict(X)
            residuals = y.to_numpy() - predictions
            rss = np.sum(residuals ** 2)
            # STEP 2: Estimate error variance
            s_squared = rss / df

            # STEP 3: Coefficient covariance matrix
            XtX = X_design.T @ X_design
            XtX_inverse = np.linalg.inv(XtX)
            covariance_matrix = s_squared * XtX_inverse
            # STEP 4: Coefficient standard errors
            standard_errors = np.sqrt(
                np.diag(covariance_matrix)
            )
            # STEP 5: Estimated coefficients
            coefficients = np.concatenate([
                [model.intercept_],
                model.coef_.ravel()
            ])
            # STEP 6: Calculate t-statistics
            t_values = coefficients / standard_errors

            # STEP 7: Two-sided p-values
            p_values = 2 * stats.t.sf(
                np.abs(t_values),
                df=df
            )

            # STEP 8: Two-sided critical value
            t_critical = stats.t.ppf(
                1 - alpha / 2,
                df=df
            )
            # Build the coefficient table
            term_names = ["Intercept"] + list(X.columns)
            coefficient_table = pd.DataFrame({
                "Term": term_names,
                "Coefficient": coefficients,
                "Standard Error": standard_errors,
                "t-statistic": t_values,
                "p-value": p_values,
                "Decision": [
                    "Reject H0" if pv < alpha
                    else "Fail to reject H0"
                    for pv in p_values
                ]
            })
            # Save results so the plot can update independently
            st.session_state["t_test_results"] = {
                "table": coefficient_table,
                "df": df,
                "alpha": alpha,
                "t_critical": t_critical,
                "n": n,
                "p": p,
                "s_squared": s_squared,
                "model_type": test_model,
                "model_terms": tuple(X.columns),
                "response": response,
                "poly_degree": degree if test_model == "Polynomial regression" else None,
                "poly_variable": poly_var if test_model == "Polynomial regression" else None,
            }
    # DISPLAY THE RESULTS
    if "t_test_results" in st.session_state:
        test = st.session_state["t_test_results"]
        # Only show results for the alpha value used
        if (
            test["alpha"] == alpha
            and test["model_type"] == test_model
            and test["model_terms"] == tuple(X.columns)
            and test["response"] == response
            and test["poly_degree"] == (
                degree if test_model == "Polynomial regression" else None
            )
            and test["poly_variable"] == (
                poly_var if test_model == "Polynomial regression" else None
            )
        ):
            st.write("Number of observations:", test["n"])
            st.write("Number of predictors:", test["p"])
            st.write("Residual degrees of freedom:", test["df"])
            st.write(
                "Estimated error variance:",
                round(test["s_squared"], 4)
            )
            st.write(
                "Critical t-values:",
                round(-test["t_critical"], 4),
                round(test["t_critical"], 4)
            )
            st.dataframe(
                test["table"].style.format({
                    "Coefficient": "{:.4f}",
                    "Standard Error": "{:.4f}",
                    "t-statistic": "{:.4f}",
                    "p-value": "{:.4g}"
                })
            )
            # VISUALIZE THE T-TEST
            st.subheader("Visualize an Individual Coefficient Test")
            selected_term = st.selectbox(
                "Select a coefficient",
                test["table"]["Term"].tolist()
            )
            selected_row = test["table"].loc[
                test["table"]["Term"] == selected_term
            ].iloc[0]

            observed_t = float(selected_row["t-statistic"])
            observed_p = float(selected_row["p-value"])

            df = test["df"]
            critical = test["t_critical"]
            # Set horizontal range for the graph
            limit = max(
                4,
                abs(observed_t) + 1,
                critical + 1
            )
            x_values = np.linspace(-limit, limit, 1000)
            y_values = stats.t.pdf(x_values, df=df)
            fig, ax = plt.subplots(figsize=(9, 5))
            # Plot Student's t-distribution
            ax.plot(
                x_values,
                y_values,
                color="navy",
                label=f"t-distribution (df={df})"
            )

            # Shade left rejection region
            ax.fill_between(
                x_values,
                y_values,
                where=x_values <= -critical,
                color="red",
                alpha=0.25
            )
            # Shade right rejection region
            ax.fill_between(
                x_values,
                y_values,
                where=x_values >= critical,
                color="red",
                alpha=0.25,
                label="Rejection regions"
            )
            # Critical limits
            ax.axvline(
                -critical,
                color="red",
                linestyle="--",
                label=f"Critical values: ±{critical:.3f}"
            )
            ax.axvline(
                critical,
                color="red",
                linestyle="--"
            )
            # Observed t-statistic
            ax.axvline(
                observed_t,
                color="green",
                linewidth=2.5,
                label=f"Observed t = {observed_t:.3f}"
            )
            ax.set_xlabel("t-statistic")
            ax.set_ylabel("Probability density")
            ax.set_title(
                f"Two-sided t-test: {selected_term}"
            )
            ax.legend()
            ax.grid(alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)
            # STATISTICAL CONCLUSION
            st.write("H0: The population coefficient equals zero.")
            st.write("H1: The population coefficient is not zero.")

            st.write("Observed t:", round(observed_t, 4))
            st.write("Two-sided p-value:", round(observed_p, 6))

            if observed_p < alpha:
                st.success(
                    f"Reject H0 at alpha = {alpha}. "
                    "The coefficient is statistically different "
                    "from zero under the model assumptions."
                )
            else:
                st.info(
                    f"Fail to reject H0 at alpha = {alpha}. "
                    "There is insufficient evidence that the "
                    "coefficient differs from zero."
                )


#F-test for nested regression models
st.subheader("Nested Model F-Test")

#Create a list of available predictors
available_terms = predictors.copy()

#Add polynomial terms for quantitative predictors
for var in quantitative:
    available_terms.append(f"{var}^2")
    available_terms.append(f"{var}^3")

#Add interaction terms for quantitative predictors
for i in range(len(quantitative)):
    for j in range(i + 1, len(quantitative)):
        available_terms.append(
            f"{quantitative[i]} * {quantitative[j]}"
        )

#Select predictors for the reduced and full models
reduced_vars = st.multiselect("Reduced model predictors", available_terms)
full_vars = st.multiselect("Full model predictors", available_terms)

#Select significance level
f_alpha = st.selectbox(
    "F-test significance level",
    [0.01, 0.05, 0.10],
    index=1
)

if st.button("Compare nested models"):

    #Check that the full model contains all reduced predictors
    if not set(reduced_vars).issubset(set(full_vars)):
        st.error("The full model must contain all reduced model predictors.")

    elif len(full_vars) <= len(reduced_vars):
        st.error("The full model must contain additional predictors.")

    else:
        #Identify original variables needed for both models
        needed_vars = predictors.copy()

        #Use identical complete-case observations for both models
        sub = data[[response] + needed_vars].dropna().copy()
        y = sub[response]

        #Create polynomial terms
        for var in quantitative:
            sub[f"{var}^2"] = sub[var] ** 2
            sub[f"{var}^3"] = sub[var] ** 3

        #Create interaction terms
        for i in range(len(quantitative)):
            for j in range(i + 1, len(quantitative)):
                x1 = quantitative[i]
                x2 = quantitative[j]
                sub[f"{x1} * {x2}"] = sub[x1] * sub[x2]

        #Convert categorical predictors into dummy variables
        expanded = pd.get_dummies(
            sub[available_terms],
            columns=[c for c in predictors if c in categorical],
            drop_first=True,
            dtype=float
        )

        #Identify columns for each model
        def get_columns(selected):
            columns = []
            for term in selected:
                if term in categorical:
                    columns.extend([
                        c for c in expanded.columns
                        if c.startswith(f"{term}_")
                    ])
                else:
                    columns.append(term)
            return columns

        reduced_cols = get_columns(reduced_vars)
        full_cols = get_columns(full_vars)

        X_reduced = expanded[reduced_cols]
        X_full = expanded[full_cols]

        #Add intercept columns
        X0 = np.column_stack([np.ones(len(sub)), X_reduced])
        X1 = np.column_stack([np.ones(len(sub)), X_full])

        #Number of observations and predictors
        n = len(sub)
        p0 = np.linalg.matrix_rank(X0)
        p1 = np.linalg.matrix_rank(X1)

        #Check that the models have sufficient degrees of freedom
        if n <= p1:
            st.error("Insufficient residual degrees of freedom.")

        elif p1 <= p0:
            st.error("The full model does not add independent predictors.")

        elif np.linalg.matrix_rank(np.column_stack([X1, X0])) > p1:
            st.error("The reduced model is not nested within the full model.")

        else:
            #Fit the reduced and full regression models
            m0 = LinearRegression().fit(X_reduced, y)
            m1 = LinearRegression().fit(X_full, y)

            #Calculate predicted values
            pred0 = m0.predict(X_reduced)
            pred1 = m1.predict(X_full)

            #Calculate residual sum of squares
            rss0 = np.sum((y - pred0)**2)
            rss1 = np.sum((y - pred1)**2)

            #Calculate degrees of freedom
            df1 = p1 - p0
            df2 = n - p1

            #Calculate F-statistic
            if rss1 <= 1e-12:
                st.error("Full model has approximately zero residual error.")
                st.stop()

            f_stat = ((rss0 - rss1) / df1) / (rss1 / df2)

            #Calculate p-value and critical F-value
            p_value = stats.f.sf(f_stat, df1, df2)
            f_critical = stats.f.ppf(1 - f_alpha, df1, df2)

            #Display model comparison results
            st.write("Number of observations:", n)
            st.write("Reduced model RSS:", round(rss0, 4))
            st.write("Full model RSS:", round(rss1, 4))
            st.write("Numerator degrees of freedom:", df1)
            st.write("Denominator degrees of freedom:", df2)
            st.write("F-statistic:", round(f_stat, 4))
            st.write("Critical F-value:", round(f_critical, 4))
            st.write("p-value:", round(p_value, 6))

            #Visualize the F-test
            st.subheader("F-Test Visualization")

            #Set horizontal range for the graph
            limit = max(5, f_critical + 2, f_stat + 2)
            x_values = np.linspace(0, limit, 1000)
            y_values = stats.f.pdf(x_values, df1, df2)

            fig, ax = plt.subplots(figsize=(9, 5))

            #Plot F-distribution
            ax.plot(x_values, y_values, color="navy",
                    label=f"F-distribution (df1={df1}, df2={df2})")

            #Shade rejection region
            ax.fill_between(
                x_values,
                y_values,
                where=x_values >= f_critical,
                color="red",
                alpha=0.25,
                label="Rejection region"
            )

            #Display critical F-value
            ax.axvline(
                f_critical,
                color="red",
                linestyle="--",
                label=f"Critical F = {f_critical:.3f}"
            )

            #Display observed F-statistic
            ax.axvline(
                f_stat,
                color="green",
                linewidth=2.5,
                label=f"Observed F = {f_stat:.3f}"
            )

            ax.set_xlabel("F-statistic")
            ax.set_ylabel("Probability density")
            ax.set_title("Nested Model F-Test")
            ax.legend()
            ax.grid(alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)

            #Statistical conclusion
            st.write("H0: The additional coefficients in the full model equal zero.")
            st.write("H1: At least one additional coefficient is not zero.")

            if p_value < f_alpha:
                st.success(
                    f"Reject H0 at alpha = {f_alpha}. "
                    "The full model provides a statistically significant "
                    "improvement over the reduced model."
                )
            else:
                st.info(
                    f"Fail to reject H0 at alpha = {f_alpha}. "
                    "There is insufficient evidence that the additional "
                    "predictors improve the model."
                )



#10-fold cross-validation
st.subheader("Cross-Validation")

#Select models to compare
cv_models = st.multiselect(
    "Select models to compare",
    ["Linear regression", "Polynomial regression", "Interaction regression"],
    default=["Linear regression", "Polynomial regression", "Interaction regression"]
)

#Allow the user to customize the random state
random_state = st.number_input(
    "Random state",
    min_value=0,
    max_value=10000,
    value=1,
    step=1
)

if st.button("Run 10-fold CV"):

    #Check that predictors are selected
    if not quantitative:
        st.warning("Select at least one quantitative predictor.")

    elif "Polynomial regression" in cv_models and not quantitative:
        st.warning("Select a polynomial predictor.")

    elif "Interaction regression" in cv_models and len(quantitative) < 2:
        st.warning("Select at least two quantitative predictors.")

    elif not cv_models:
        st.warning("Select at least one model.")

    else:
        #Use the same complete-case observations for all models
        cv_vars = list(dict.fromkeys(
            quantitative + [c for c in predictors if c in categorical]
        ))
        clean = data[[response] + cv_vars].dropna()
        X = clean[cv_vars]
        y = clean[response]

        #Create the same 10 folds for every model
        if len(clean) < 10:
            st.error("At least 10 complete observations are required.")

        else:
            kf = KFold(
                n_splits=10,
                shuffle=True,
                random_state=int(random_state)
            )

            #Store cross-validation results
            results = []

            for model_name in cv_models:
                fold_mse = []

                #Fit on training folds and evaluate on test fold
                for train_index, test_index in kf.split(X):
                    X_train = X.iloc[train_index]
                    X_test = X.iloc[test_index]
                    y_train = y.iloc[train_index]
                    y_test = y.iloc[test_index]

                    #Linear regression
                    if model_name == "Linear regression":
                        preprocessor = ColumnTransformer([
                            ("numeric", "passthrough", quantitative),
                            ("categorical", OneHotEncoder(
                                handle_unknown="ignore"
                            ), [c for c in cv_vars if c in categorical])
                        ])

                    #Polynomial regression
                    elif model_name == "Polynomial regression":
                        preprocessor = ColumnTransformer([
                            ("polynomial", PolynomialFeatures(
                                degree=degree,
                                include_bias=False
                            ), [poly_var])
                        ])

                    #Interaction regression
                    else:
                        preprocessor = ColumnTransformer([
                            ("interaction", PolynomialFeatures(
                                degree=2,
                                interaction_only=True,
                                include_bias=False
                            ), [x1, x2])
                        ])

                    #Fit transformations and regression on training data
                    pipeline = Pipeline([
                        ("preprocessor", preprocessor),
                        ("model", LinearRegression())
                    ])

                    pipeline.fit(X_train, y_train)

                    #Predict held-out observations
                    predictions = pipeline.predict(X_test)

                    #Calculate mean squared error
                    mse = mean_squared_error(y_test, predictions)
                    fold_mse.append(mse)

                #Save average and standard deviation of MSE
                results.append({
                    "Model": model_name,
                    "Mean CV MSE": np.mean(fold_mse),
                    "SD CV MSE": np.std(fold_mse, ddof=1)
                })

            #Display model comparison table
            results_table = pd.DataFrame(results)
            results_table = results_table.sort_values("Mean CV MSE")

            st.dataframe(
                results_table.style.format({
                    "Mean CV MSE": "{:.4f}",
                    "SD CV MSE": "{:.4f}"
                })
            )

            #Identify model with lowest CV MSE
            best_model = results_table.iloc[0]["Model"]
            st.success(f"Lowest CV MSE: {best_model}")