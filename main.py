# ============================================================
# 🌍 HOUSE SIZE PRICE PREDICTION SYSTEM
# Linear Regression | Premium UI | Performance Improved
# Developed by Dharanidharan
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64
import os
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="House Size Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ------------------------------------------------------------
# BACKGROUND IMAGE
# ------------------------------------------------------------
def set_bg(image_file):
    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        .block-container {{
            background: rgba(0,0,0,0.75);
            padding: 2rem;
            border-radius: 20px;
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0f2027, #203a43, #2c5364);
            color: white;
        }}
        h1, h2, h3, h4, h5, h6, p, label {{
            color: white !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg(os.path.join(os.getcwd(), "background.png"))

# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------
st.title("🏠 House Size Price Prediction")
st.markdown("### Machine Learning Project using Linear Regression")

# ------------------------------------------------------------
# LOAD & TRAIN MODEL (IMPROVED)
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    data = pd.read_csv("Housing.csv")

    # Remove outliers (IQR)
    Q1 = data["price"].quantile(0.25)
    Q3 = data["price"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    data = data[(data["price"] >= lower) & (data["price"] <= upper)]

    data_encoded = pd.get_dummies(data, drop_first=True)

    X = data_encoded.drop("price", axis=1)
    y = data_encoded["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_poly)
    X_test_scaled = scaler.transform(X_test_poly)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    return model, scaler, poly, X.columns, r2, mae, mse, data


model, scaler, poly, feature_columns, r2, mae, mse, dataset = load_model()

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
st.sidebar.title("📌 Navigation")

menu = st.sidebar.selectbox(
    "",
    ["🏠 Predict Price", "📊 Dashboard", "📈 Model Performance"]
)

st.sidebar.markdown("---")

st.sidebar.markdown("## 📘 Project Overview")
st.sidebar.markdown("""
This project predicts house prices using **Linear Regression**.

### 🔹 Workflow Steps:
1. Data Cleaning  
2. Outlier Removal (IQR Method)  
3. Categorical Encoding  
4. Polynomial Feature Engineering  
5. Feature Scaling  
6. Model Training  
7. Performance Evaluation  
8. Deployment using Streamlit  

Built for real-world property estimation.
""")

st.sidebar.markdown("---")

st.sidebar.markdown("## 📊 Model Details")
st.sidebar.markdown(f"""
• Algorithm: Linear Regression  
• Polynomial Degree: 2  
• R² Score: {r2:.2f}  
• MAE: {mae:,.2f}  
""")

st.sidebar.markdown("---")

st.sidebar.markdown("## 👨‍💻 Developer Info")
st.sidebar.markdown("**Dharanidharan**")
st.sidebar.markdown(" Ml Engineer | Data Scientist ")
st.sidebar.markdown("📧 dharanidharand760@gmail.com")
st.sidebar.markdown("📱 6369389053")

# ------------------------------------------------------------
# PDF REPORT FUNCTION
# ------------------------------------------------------------
def generate_report(user_inputs, prediction):
    file_path = "Housing_Price_Report.pdf"
    doc = SimpleDocTemplate(file_path, pagesize=A4)
    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("<b>House Size Price Prediction Report</b>", styles['Title']))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(f"Generated On: {datetime.now()}", styles['Normal']))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Developer Information</b>", styles['Heading2']))
    elements.append(Paragraph("Developed By: Dharanidharan", styles['Normal']))
    elements.append(Paragraph("Email: taranidharan.d760@gmail.com", styles['Normal']))
    elements.append(Paragraph("Mobile: 6369389053", styles['Normal']))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>User Input Details</b>", styles['Heading2']))
    for key, value in user_inputs.items():
        elements.append(Paragraph(f"{key}: {value}", styles['Normal']))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Prediction Result</b>", styles['Heading2']))
    elements.append(Paragraph(f"Predicted Price: ₹ {prediction:,.2f}", styles['Normal']))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("<b>Model Performance</b>", styles['Heading2']))
    elements.append(Paragraph(f"R2 Score: {r2:.2f}", styles['Normal']))
    elements.append(Paragraph(f"Mean Absolute Error: {mae:,.2f}", styles['Normal']))
    elements.append(Paragraph(f"Mean Squared Error: {mse:,.2f}", styles['Normal']))

    doc.build(elements)
    return file_path

# ------------------------------------------------------------
# PREDICTION SECTION
# ------------------------------------------------------------
if menu == "🏠 Predict Price":

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (Square Feet)", min_value=300, step=50)
        bedrooms = st.number_input("Bedrooms", min_value=1)
        bathrooms = st.number_input("Bathrooms", min_value=1)
        stories = st.number_input("Stories", min_value=1)

    with col2:
        parking = st.number_input("Parking Spaces", min_value=0)
        mainroad = st.selectbox("Main Road Access", ["Yes", "No"])
        airconditioning = st.selectbox("Air Conditioning", ["Yes", "No"])
        furnishing = st.selectbox(
            "Furnishing Status",
            ["Unfurnished", "Semi-furnished", "Furnished"]
        )

    if st.button("✨ Predict Property Value ✨"):

        input_df = pd.DataFrame(columns=feature_columns)
        input_df.loc[0] = 0

        input_df["area"] = area
        input_df["bedrooms"] = bedrooms
        input_df["bathrooms"] = bathrooms
        input_df["stories"] = stories
        input_df["parking"] = parking

        if "mainroad_yes" in input_df.columns:
            input_df["mainroad_yes"] = 1 if mainroad == "Yes" else 0
        if "airconditioning_yes" in input_df.columns:
            input_df["airconditioning_yes"] = 1 if airconditioning == "Yes" else 0
        if "furnishingstatus_semi-furnished" in input_df.columns:
            input_df["furnishingstatus_semi-furnished"] = 1 if furnishing == "Semi-furnished" else 0
        if "furnishingstatus_unfurnished" in input_df.columns:
            input_df["furnishingstatus_unfurnished"] = 1 if furnishing == "Unfurnished" else 0

        input_poly = poly.transform(input_df)
        input_scaled = scaler.transform(input_poly)
        prediction = model.predict(input_scaled)[0]

        st.balloons()
        st.success(f"🏷 Estimated Property Value: ₹ {prediction:,.2f}")

        user_inputs = {
            "Area": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Stories": stories,
            "Parking": parking,
            "Main Road Access": mainroad,
            "Air Conditioning": airconditioning,
            "Furnishing Status": furnishing
        }

        report_file = generate_report(user_inputs, prediction)

        with open(report_file, "rb") as file:
            st.download_button(
                label="📄 Download Detailed Report",
                data=file,
                file_name="Housing_Price_Report.pdf",
                mime="application/pdf"
            )

# ------------------------------------------------------------
# DASHBOARD
# ------------------------------------------------------------
elif menu == "📊 Dashboard":

    st.subheader("📊 Price Distribution")
    fig1, ax1 = plt.subplots()
    ax1.hist(dataset["price"], bins=30)
    st.pyplot(fig1)

    st.subheader("🔥 Correlation Heatmap")
    fig2, ax2 = plt.subplots()
    corr = dataset.corr(numeric_only=True)
    cax = ax2.matshow(corr)
    fig2.colorbar(cax)
    st.pyplot(fig2)

# ------------------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------------------
elif menu == "📈 Model Performance":

    st.metric("R2 Score", f"{r2:.2f}")
    st.metric("Mean Absolute Error (MAE)", f"{mae:,.2f}")
    st.metric("Mean Squared Error (MSE)", f"{mse:,.2f}")