import joblib

# Load saved model
model = joblib.load("outputs/models/best_model.joblib")

# Get news input
news = input("Enter news text: ")

# Predict news
result = model.predict([news])

print("\nPrediction:", result[0])