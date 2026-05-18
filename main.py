# Import pandas for handling dataset
import pandas as pd

# Import train_test_split to divide data into training and testing sets
from sklearn.model_selection import train_test_split

# Import Logistic Regression model
from sklearn.linear_model import LogisticRegression

# Import accuracy_score to check model performance
from sklearn.metrics import accuracy_score


# -------------------------------
# STEP 1: LOAD THE DATASET
# -------------------------------

# Read the CSV file
data = pd.read_csv("student_performance_dataset.csv")


# -------------------------------
# STEP 2: SELECT FEATURES & LABEL
# -------------------------------

# Features (Input variables used for prediction)
X = data[['StudyHours', 'Attendance', 'SleepHours',
          'PreviousMarks', 'Assignments']]

# Label / Target variable
# Result column contains PASS(1) or FAIL(0)
y = data['Result']


# -------------------------------
# STEP 3: SPLIT THE DATASET
# -------------------------------

# Split data into:
# 80% Training Data
# 20% Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# -------------------------------
# STEP 4: CREATE THE MODEL
# -------------------------------

# Create Logistic Regression model
model = LogisticRegression()


# -------------------------------
# STEP 5: TRAIN THE MODEL
# -------------------------------

# Train model using training data
model.fit(X_train, y_train)


# -------------------------------
# STEP 6: MAKE PREDICTIONS
# -------------------------------

# Predict results for test data
predictions = model.predict(X_test)


# -------------------------------
# STEP 7: CHECK ACCURACY
# -------------------------------

# Calculate model accuracy
accuracy = accuracy_score(y_test, predictions)

# Print accuracy percentage
print("Model Accuracy:", accuracy * 100, "%")


# -------------------------------
# STEP 8: CUSTOM USER INPUT
# -------------------------------

# Take input from user

study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance: "))
sleep_hours = float(input("Enter Sleep Hours: "))
previous_marks = float(input("Enter Previous Marks: "))
assignments = int(input("Assignments Completed? (1=yes,0=no): "))


# -------------------------------
# STEP 9: STORE USER DATA
# -------------------------------

# Store input values in list format
new_data = [[study_hours,
             attendance,
             sleep_hours,
             previous_marks,
             assignments]]


# -------------------------------
# STEP 10: PREDICT RESULT
# -------------------------------

# Predict PASS or FAIL
result = model.predict(new_data)


# -------------------------------
# STEP 11: DISPLAY FINAL OUTPUT
# -------------------------------

# Check prediction result

if result[0] == 1:
    print("Prediction: PASS")

else:
    print("Prediction: FAIL")