from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# =========================
# Load model safely
# =========================
model = None
vectorizer = None

try:
    model = pickle.load(open("models/spam_model.pkl", "rb"))
    vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
    print("✅ Model loaded successfully!")
except Exception as e:
    print("❌ Error loading model:", e)

# =========================
# Home route
# =========================
@app.route('/')
def home():
    return render_template("index.html")

# =========================
# Prediction route
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        message = request.form.get('message', '')

        if not message:
            return render_template("index.html", prediction_text="⚠️ Please enter a message")

        # Transform and predict
        data = vectorizer.transform([message])
        prediction = model.predict(data)[0]

        result = "Spam ❌" if prediction == 1 else "Not Spam ✅"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return f"Error: {e}"

# =========================
# Test route (for debugging)
# =========================
@app.route('/test')
def test():
    return "Flask is working ✅"

# =========================
# Run app (important for deployment)
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
