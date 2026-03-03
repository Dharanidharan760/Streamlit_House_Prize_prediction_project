------------------------------- House Size Price Prediction System
About This Project_________________

--------------------------------------------------------------------------------------------------
This project is a Machine Learning web application that predicts house prices based on property features such as area, number of bedrooms, bathrooms, parking availability, furnishing status, and more.

I built this project to understand how real estate pricing works and how different house features influence the final property value. The application is developed using Python and deployed using Streamlit with a clean and interactive user interface.

----------------------------------------------------------------------------------------------------
What This Project Does

Takes user input for house features

Cleans and processes the dataset

Removes outliers using the IQR method

Applies polynomial feature engineering

Scales features using StandardScaler

Trains a Linear Regression model

Predicts the estimated property price

Generates a downloadable PDF report

Displays model performance metrics

Machine Learning Approach

The model uses:

Linear Regression

Polynomial Features (Degree 2)

Feature Scaling

Train-Test Split

Evaluation using R² Score, MAE, and MSE

The goal was not just prediction, but improving performance step by step and understanding how preprocessing affects accuracy.

Technologies Used

Python

Streamlit

Pandas

NumPy

Scikit-learn

Matplotlib

ReportLab