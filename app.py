from pathlib import Path
import pickle

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = Path(__file__).resolve().parent / "titanic_model.pkl"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

# Load the saved model. This model needs NumPy 2.x.
with MODEL_PATH.open("rb") as model_file:
    try:
        model = pickle.load(model_file)
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("numpy._core"):
            raise RuntimeError(
                "This model needs NumPy 2.x. In this app folder, run: "
                "python -m pip install -r requirements.txt"
            ) from error
        raise


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    try:
        # These number encodings must match the model's training data:
        # Sex: female=0, male=1
        # Embarked: Cherbourg=0, Queenstown=1, Southampton=2
        pclass = int(request.form["pclass"])
        sex_code = int(request.form["sex"])
        age = float(request.form["age"])
        sibsp = int(request.form["sibsp"])
        parch = int(request.form["parch"])
        fare = float(request.form["fare"])
        embarked_code = int(request.form["embarked"])

        if pclass not in (1, 2, 3):
            raise ValueError("Passenger class must be 1, 2, or 3.")
        if sex_code not in (0, 1):
            raise ValueError("Choose a valid sex value.")
        if embarked_code not in (0, 1, 2):
            raise ValueError("Choose a valid embarkation port.")
        if age < 0 or fare < 0 or sibsp < 0 or parch < 0:
            raise ValueError("Age, fare, and family counts cannot be negative.")

        passenger = pd.DataFrame(
            [[pclass, sex_code, age, sibsp, parch, fare, embarked_code]],
            columns=FEATURES,
        )

        prediction = int(model.predict(passenger)[0])
        survived_index = list(model.classes_).index(1)
        probability = float(
            model.predict_proba(passenger)[0][survived_index]
        )

        return render_template(
            "result.html",
            prediction=prediction,
            probability=probability,
            pclass=f"{pclass} ({('First', 'Second', 'Third')[pclass - 1]} Class)",
            sex="Female" if sex_code == 0 else "Male",
            age=age,
            sibsp=sibsp,
            parch=parch,
            fare=f"£{fare:.2f}",
            embarked={
                0: "Cherbourg (C)",
                1: "Queenstown (Q)",
                2: "Southampton (S)",
            }[embarked_code],
        )

    except (KeyError, TypeError, ValueError) as error:
        return render_template("index.html", error=str(error)), 400


if __name__ == "__main__":
    app.run(debug=False)