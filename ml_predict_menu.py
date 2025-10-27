# ml_predict_menu.py
# Machine Learning Program with multiple functions
# Predicts student pass/fail based on study hours

import numpy as np
from sklearn.linear_model import LinearRegression

# Global variables
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]])   # study hours
y = np.array([20, 30, 40, 50, 60, 70, 80, 90])           # corresponding scores
model = LinearRegression()

# 1️⃣ Function to train the model
def train_model():
    model.fit(X, y)
    print("\n✅ Model trained successfully!")

# 2️⃣ Function to show the training data
def show_training_data():
    print("\n📘 Current Training Data:")
    print("----------------------------")
    print("Study Hours | Score")
    print("----------------------------")
    for hours, score in zip(X.flatten(), y):
        print(f"{hours:^12}| {score}")
    print("----------------------------")

# 3️⃣ Function to add new data
def add_training_data():
    global X, y
    try:
        hours = float(input("\nEnter new study hours: "))
        score = float(input("Enter corresponding score: "))
        X = np.append(X, [[hours]], axis=0)
        y = np.append(y, score)
        print("✅ New data added successfully!")
    except ValueError:
        print("❌ Invalid input! Please enter numeric values only.")

# 4️⃣ Function to predict based on user input
def predict_result():
    try:
        hours = float(input("\nEnter number of study hours: "))
        predicted_score = model.predict(np.array([[hours]]))[0]
        print(f"\nPredicted Score: {predicted_score:.2f}")
        if predicted_score >= 50:
            print("Result: ✅ PASS")
        else:
            print("Result: ❌ FAIL")
    except ValueError:
        print("❌ Invalid input! Please enter numeric values only.")

# 5️⃣ Menu function
def menu():
    while True:
        print("\n=== Student ML Predictor ===")
        print("1. Train the Model")
        print("2. Show Training Data")
        print("3. Add New Training Data")
        print("4. Predict Result")
        print("5. Exit")

        choice = input("Enter your choice (1-5): ")

        if choice == "1":
            train_model()
        elif choice == "2":
            show_training_data()
        elif choice == "3":
            add_training_data()
        elif choice == "4":
            predict_result()
        elif choice == "5":
            print("👋 Exiting program. Goodbye!")
            break
        else:
            print("❌ Invalid choice! Please select from 1–5.")

# 6️⃣ Start program
menu()
