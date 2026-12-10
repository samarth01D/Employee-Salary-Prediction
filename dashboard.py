
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os

# Page Configuration
st.set_page_config(
    page_title="Employee Salary Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dashboard Title
st.title("📊 Employee Salary Prediction Dashboard")
st.write("Employee Salary Analysis and Prediction System")

# Load Dataset
df = pd.read_csv("dataset/employee_salary_data.csv")
# Prepare model input columns
df_clean = pd.read_csv("dataset/employee_salary_data_cleaned.csv")

X = df_clean.drop("salary", axis=1)

X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)
st.write("Number of model features:", len(X.columns))
st.write("Model feature names:", X.columns.tolist())

# Display Dataset
st.subheader("Employee Dataset")

st.write("Total Employee Records:", len(df))

st.dataframe(df.head(10))

# Dataset Information
st.subheader("Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Employees", len(df))

with col2:
    st.metric("Average Salary", f"₹ {df['salary'].mean():,.2f}")

st.success("Employee dataset loaded successfully!")

# =====================================
# STEP 31: DATA VISUALIZATION
# =====================================

st.header("📈 Employee Salary Analysis")

# Graph 1: Salary Distribution
st.subheader("1. Salary Distribution")

fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.hist(df["salary"], bins=30)
ax1.set_xlabel("Salary")
ax1.set_ylabel("Number of Employees")
ax1.set_title("Employee Salary Distribution")

st.pyplot(fig1)
plt.close(fig1)


# Graph 2: Experience vs Salary
st.subheader("2. Experience vs Salary")

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.scatter(df["experience"], df["salary"])
ax2.set_xlabel("Years of Experience")
ax2.set_ylabel("Salary")
ax2.set_title("Experience vs Salary")

st.pyplot(fig2)
plt.close(fig2)


# Graph 3: Average Salary by Education
st.subheader("3. Average Salary by Education")

avg_salary = df.groupby("education_level")["salary"].mean()

fig3, ax3 = plt.subplots(figsize=(10, 4))
avg_salary.plot(kind="bar", ax=ax3)
ax3.set_xlabel("Education Level")
ax3.set_ylabel("Average Salary")
ax3.set_title("Average Salary by Education Level")
plt.xticks(rotation=0)

st.pyplot(fig3)
plt.close(fig3)

st.success("All 3 charts displayed successfully!")
st.write("Employee Salary Analysis and Prediction System")

# =====================================
# STEP 32: DASHBOARD KPI CARDS
# =====================================

st.header("📊 Employee Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Employees", f"{len(df):,}")

with col2:
    st.metric("Average Salary", f"₹ {df['salary'].mean():,.2f}")

with col3:
    st.metric("Maximum Salary", f"₹ {df['salary'].max():,.2f}")

with col4:
    st.metric("Minimum Salary", f"₹ {df['salary'].min():,.2f}")
df = pd.read_csv("dataset/employee_salary_data.csv")

# =====================================
# STEP 33: LOAD TRAINED MODEL
# =====================================

model_path = "salary_prediction_model.pkl"

with open(model_path, "rb") as file:
    loaded_model = pickle.load(file)

st.success("Salary prediction model loaded successfully!")

# =====================================
# STEP 34: EMPLOYEE SALARY PREDICTION
# =====================================

st.header("💼 Predict Employee Salary")

st.write("Enter employee details below:")

with st.form("salary_prediction_form"):

    experience = st.number_input(
        "Years of Experience",
        min_value=0,
        max_value=50,
        value=5
    )

    age = st.number_input(
        "Employee Age",
        min_value=18,
        max_value=100,
        value=25
    )

    education = st.selectbox(
        "Education Level",
        ["High School", "Bachelor's", "Master's", "PhD"]
    )

    location = st.selectbox(
        "Location",
        ["Rural", "Suburban", "Urban"]
    )

    job_title = st.selectbox(
        "Job Title",
        sorted(df["job_title"].dropna().unique())
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    predict_button = st.form_submit_button("Predict Salary")



# =====================================
# STEP 35: SALARY PREDICTION
# =====================================


if predict_button:

    # Create employee information
    employee = pd.DataFrame([{
        "experience": experience,
        "age": age,
        "education_level": education,
        "location": location,
        "job_title": job_title,
        "gender": gender
    }])

    # Encode employee information
    employee_encoded = pd.get_dummies(
        employee,
        dtype=int
    )

    # Match training columns
    employee_encoded = employee_encoded.reindex(
        columns=X.columns,
        fill_value=0
    )

    # Display input information
    st.dataframe(employee_encoded)

    st.write("Model features:", len(X.columns))
    st.write("Input features:", len(employee_encoded.columns))

    # Predict salary
    prediction = loaded_model.predict(employee_encoded)

    # Display result
    st.success(
        f"Predicted Employee Salary: ₹ {prediction[0]:,.2f}"
    )
