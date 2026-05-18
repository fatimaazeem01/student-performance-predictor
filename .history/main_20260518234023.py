import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and labels
X = data[['StudyHours', 'Attendance', 'SleepHours', 'PreviousMarks', 'Assignments']]
y = data['Result']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy * 100, "%")

# Custom Prediction
study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance: "))
sleep_hours = float(input("Enter Sleep Hours: "))
previous_marks = float(input("Enter Previous Marks: "))
assignments = int(input("Assignments Completed? (1=yes,0=no): "))

new_data = [[study_hours, attendance, sleep_hours, previous_marks, assignments]]

result = model.predict(new_data)

if result[0] == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")