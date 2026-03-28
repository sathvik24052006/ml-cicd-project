from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Split same way as training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Load model
model = joblib.load("model.pkl")

# Predict
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy}")

# Condition for CI/CD
if accuracy < 0.8:
    print("Model failed ❌")
    exit(1)
else:
    print("Model passed ✅")