import math
from pathlib import Path

import joblib
import pandas as pd


CUTS = ("Fair", "Good", "Very Good", "Premium", "Ideal")
COLORS = tuple("DEFGHIJ")
CLARITIES = ("I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF")


def prompt_choice(label, choices, normalize):
    allowed = {normalize(choice): choice for choice in choices}
    while True:
        value = input(f"{label} ({', '.join(choices)}): ").strip()
        if normalize(value) in allowed:
            return allowed[normalize(value)]
        print(f"Please enter one of: {', '.join(choices)}.")


def predict_price(model_data):
    while True:
        value = input("Carat: ").strip()
        try:
            carat = float(value)
            if math.isfinite(carat) and carat > 0:
                break
        except ValueError:
            pass
        print("Please enter a positive number for carat.")

    cut = prompt_choice("Cut", CUTS, str.casefold)
    color = prompt_choice("Color", COLORS, str.upper)
    clarity = prompt_choice("Clarity", CLARITIES, str.upper)

    # Match the training encoding and saved feature order.
    features = pd.get_dummies(
        pd.DataFrame([{"carat": carat, "cut": cut, "color": color, "clarity": clarity}]),
        columns=["cut", "color", "clarity"],
        dtype=int,
    ).reindex(columns=model_data["feature_columns"], fill_value=0)

    price = model_data["model"].predict(features)[0]
    print(f"Predicted price: ${price:,.2f}")


def main():
    model_path = Path(__file__).with_name("model.joblib")
    model_data = joblib.load(model_path)

    while True:
        print("\nDiamond Price Predictor")
        print("1. Predict diamond price")
        print("2. Coming soon")
        print("3. Exit")
        choice = input("Choose an option (1-3): ").strip()

        if choice == "1":
            predict_price(model_data)
        elif choice == "2":
            print("This option is not implemented yet.")
        elif choice == "3":
            print("Goodbye.")
            break
        else:
            print("Please choose 1, 2, or 3.")


if __name__ == "__main__":
    main()
