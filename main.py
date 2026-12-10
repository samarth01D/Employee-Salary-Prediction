import pandas as pd
# Load employee salary dataset

df = pd.read_csv("dataset/employee_salary_data.csv")

# Display first five records

print(df.head())

# Display last five records
print(df.tail())

# Display dataset shape
print(df.shape)

# Display column names
print(df.columns)

# Display dataset information
print(df.info())

# Display statistical summary
print(df.describe())

df.info()


# Check complete dataset
print("\n--- COMPLETE DATASET ---")
print(df.to_string())

# Check exact column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# Check dataset information
print("\n--- DATASET INFORMATION ---")
df.info()

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# Remove duplicate records
df_clean = df.drop_duplicates().copy()

# Check cleaning results
print("\n--- DUPLICATE REMOVAL RESULTS ---")
print("Original records:", len(df))
print("Records after removing duplicates:", len(df_clean))
print("Duplicates remaining:", df_clean.duplicated().sum())

# Save cleaned dataset
df_clean.to_csv("dataset/employee_salary_data_cleaned.csv", index=False)

print("Cleaned dataset saved successfully!")



# Check invalid values

print("\n--- INVALID VALUE CHECK ---")

# Display dataset column names
print("\n--- DATASET COLUMN NAMES ---")
print(df_clean.columns.tolist())

# Display column names
print("\n--- DATASET COLUMN NAMES ---")
print(df_clean.columns.tolist())


# Display dataset column names
print("\n--- DATASET COLUMN NAMES ---")
print(df_clean.columns.tolist())


# Check invalid values

print("\n--- INVALID VALUE CHECK ---")

print("Invalid Age values:", (df_clean["age"] <= 0).sum())

print("Invalid Experience values:",
      (df_clean["experience"] < 0).sum())

print("Invalid Salary values:",
      (df_clean["salary"] <= 0).sum())

# Check missing values

print("\n--- MISSING VALUE CHECK ---")

print(df_clean.isnull().sum())

print("\nTotal missing values:",
      df_clean.isnull().sum().sum())


# Check data types

print("\n--- DATA TYPES ---")

print(df_clean.dtypes)

print("\n--- DATASET INFORMATION ---")

df_clean.info()


# Statistical analysis

print("\n--- STATISTICAL SUMMARY ---")

print(df_clean.describe())


# Check unique categorical values

print("\n--- CATEGORICAL VALUE ANALYSIS ---")

print("\nEducation Levels:")
print(df_clean["education_level"].value_counts())

print("\nLocations:")
print(df_clean["location"].value_counts())

print("\nJob Titles:")
print(df_clean["job_title"].nunique())

print("\nGender:")
print(df_clean["gender"].value_counts())


# Display unique job titles

print("\n--- UNIQUE JOB TITLES ---")

print(df_clean["job_title"].unique())



import matplotlib.pyplot as plt


# =====================================
# STEP 14, 15 & 16: DATA VISUALIZATION
# =====================================

import matplotlib.pyplot as plt

print("\n--- VISUALIZATION STARTED ---")

# Step 14: Salary Distribution
plt.figure(figsize=(10, 5))
plt.hist(df_clean["salary"], bins=30)
plt.title("Employee Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.show()

print("Step 14 completed")


# Step 15: Experience vs Salary
plt.figure(figsize=(10, 5))
plt.scatter(df_clean["experience"], df_clean["salary"])
plt.title("Experience vs Salary")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.tight_layout()
plt.show()

print("Step 15 completed")


# Step 16: Average Salary by Education
avg_salary = df_clean.groupby("education_level")["salary"].mean()

print("\nAverage Salary by Education:")
print(avg_salary)

plt.figure(figsize=(10, 5))
avg_salary.plot(kind="bar")
plt.title("Average Salary by Education Level")
plt.xlabel("Education Level")
plt.ylabel("Average Salary")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print("Step 16 completed")
print("\n--- VISUALIZATION COMPLETED ---")

# Step 17: Feature Engineering

# Select input features
print("\nChecking Column Names:")
print(df_clean.columns.tolist())
X = X = df_clean.drop("salary", axis=1)
# Select target variable
y = df_clean["salary"]

print("\nStep 17: Feature Engineering Started")

print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

print("Step 17.1 Completed")

X = X = df_clean.drop("salary", axis=1)
# Step 17.2: Encoding Categorical Variables

X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nStep 17.2: Categorical Encoding Completed")

print("\nEncoded Input Features:")
print(X.head())

print("\nNew Input Shape:", X.shape)

print("\nData Types:")
print(X.dtypes)
# Step 17.3: Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nStep 17.3: Train-Test Split Completed")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)
# Step 18: Machine Learning Model

from sklearn.linear_model import LinearRegression

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("\nStep 18: Linear Regression Model Training Completed")

# Step 19: Model Evaluation

# Make predictions
y_pred = model.predict(X_test)

print("\nStep 19: Salary Predictions")

print("Actual Salaries:")
print(y_test.head(10).values)

print("\nPredicted Salaries:")
print(y_pred[:10])

# Step 19.2: Model Performance Evaluation

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
# Step 20: Actual vs Predicted Salary

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salary")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.show()

print("Step 20 Completed")

# Step 21: Save Trained Model

import pickle

with open("salary_prediction_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nStep 21: Model Saved Successfully")

# Step 22: Load Saved Model

with open("salary_prediction_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

print("\nStep 22: Model Loaded Successfully")

# Step 23: Predict Salary for New Employee

new_employee = pd.DataFrame([{
    "experience": 5,
    "age": 25,
    "education_level_Master's": 0,
    "education_level_PhD": 0,
    "education_level_High School": 0,
    "location_Suburban": 0,
    "location_Urban": 1,
    "job_title_Customer Support": 0,
    "job_title_Data Analyst": 1,
    "job_title_Data Scientist": 0,
    "job_title_Director": 0,
    "job_title_HR Manager": 0,
    "job_title_Marketing Executive": 0,
    "job_title_Product Manager": 0,
    "job_title_Software Engineer": 0,
    "job_title_Technician": 0,
    "gender_Male": 1
}])

new_employee = new_employee[X.columns]

predicted_salary = loaded_model.predict(new_employee)

print("\nStep 23: New Employee Salary Prediction")
print("Predicted Salary: ₹", round(predicted_salary[0], 2))

# ==========================================
# STEP 24: USER INPUT AND SALARY PREDICTION
# ==========================================

print("\n--- Employee Salary Prediction System ---")

# 1. Get employee details
experience = int(input("Enter years of experience: "))
age = int(input("Enter employee age: "))

education = input("Enter education (High School/Bachelor's/Master's/PhD): ").strip()
location = input("Enter location (Rural/Suburban/Urban): ").strip()
job_title = input("Enter job title: ").strip()
gender = input("Enter gender (Male/Female): ").strip()


# 2. Validate numerical inputs
if experience < 0 or experience > 50:
    raise ValueError("Experience must be between 0 and 50.")

if age < 18 or age > 100:
    raise ValueError("Age must be between 18 and 100.")


# 3. Validate categorical inputs
valid_education = [
    "High School", "Bachelor's", "Master's", "PhD"
]

valid_location = ["Rural", "Suburban", "Urban"]

valid_gender = ["Male", "Female"]

valid_job_titles = df_clean["job_title"].unique().tolist()

if education not in valid_education:
    raise ValueError("Invalid education level.")

if location not in valid_location:
    raise ValueError("Invalid location.")

if gender not in valid_gender:
    raise ValueError("Invalid gender.")

if job_title not in valid_job_titles:
    raise ValueError("Invalid job title.")


# 4. Create employee DataFrame
employee = pd.DataFrame([{
    "experience": experience,
    "age": age,
    "education_level": education,
    "location": location,
    "job_title": job_title,
    "gender": gender
}])


# 5. Encode categorical data
employee_encoded = pd.get_dummies(employee, dtype=int)

# Match training columns
employee_encoded = employee_encoded.reindex(
    columns=X.columns,
    fill_value=0
)


# 6. Predict salary
final_prediction = loaded_model.predict(employee_encoded)


# 7. Display result
print("\n--- Salary Prediction Result ---")
print(f"Predicted Salary: ₹ {final_prediction[0]:.2f}")

print("\nStep 24 completed successfully!")

