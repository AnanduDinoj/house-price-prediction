from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load your model and feature pipeline encoders
# Ensure these four files are placed in the exact same directory as app.py
model = joblib.load("shoe_price_model.pkl")
le_brand = joblib.load("brand_encoder.pkl")
le_color = joblib.load("color_encoder.pkl")
le_size = joblib.load("size_encoder.pkl")


@app.route("/")
def home():
    # Pass None initially so the user interface template hides result layout windows
    return render_template("index.html", prediction=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form

        # Extract values from drop-down form elements
        brand = data["brand"].strip().lower()
        color = data["color"].strip().lower()
        size = str(data["size"]).strip()

        # Convert drop-down text configurations via label encoding mapping keys
        brand_encoded = le_brand.transform([brand])[0]
        color_encoded = le_color.transform([color])[0]
        size_encoded = le_size.transform([size])[0]

        # Matrix alignment matching your model training design:
        # X = df[['brand_encoded', 'color_encoded', 'size_encoded']]
        features = np.array([[brand_encoded, color_encoded, size_encoded]])

        # Execute prediction mapping to target variable 'offer_price'
        prediction = model.predict(features)[0]

        # Return the template retaining the form selection positions active
        return render_template(
            "index.html",
            prediction=round(float(prediction), 2),
            selected_brand=data["brand"],
            selected_color=data["color"],
            selected_size=data["size"]
        )
        
    except Exception as e:
        # Capture unseen/unfitted labels or vocabulary mismatches safely
        return render_template("index.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True)