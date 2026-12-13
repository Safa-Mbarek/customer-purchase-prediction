from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})


# Charger le modèle
model = joblib.load("purchase_model.pkl")

# Colonnes EXACTES du modèle
MODEL_COLUMNS = [
    'Age',
    'Gender',
    'AnnualIncome',
    'NumberOfPurchases',
    'ProductCategory',
    'TimeSpentOnWebsite',
    'LoyaltyProgram',
    'DiscountsAvailed'
]

@app.route("/")
def home():
    return "API OK"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        print("INPUT RECEIVED:", data)

        # Construire DataFrame avec bonnes colonnes
        df = pd.DataFrame([[ 
            data['Age'],
            data['Gender'],
            data['AnnualIncome'],
            data['NumberOfPurchases'],
            data['ProductCategory'],
            data['TimeSpentOnWebsite'],
            data['LoyaltyProgram'],
            data['DiscountsAvailed']
        ]], columns=MODEL_COLUMNS)

        print("DATAFRAME READY:\n", df)

        prediction = model.predict(df)[0]

        return jsonify({"purchase": int(prediction)})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500

#Démarre le serveur Flask en mode développement.
if __name__ == "__main__":
    app.run(debug=True)