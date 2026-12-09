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


def prompt_positive_number(label):
    while True:
        value = input(f"{label}: ").strip()
        try:
            number = float(value)
            if math.isfinite(number) and number > 0:
                return number
        except ValueError:
            pass
        print(f"Please enter a positive number for {label.lower()}.")


def prompt_budget():
    while True:
        value = input("Budget in dollars: ").strip()
        try:
            budget = float(value)
            if math.isfinite(budget) and budget >= 0:
                return budget
        except ValueError:
            pass
        print("Please enter a non-negative dollar amount for the budget.")


def build_features(model_data, carats, cut, color, clarity):
    # Match the training encoding and saved feature order.
    return pd.get_dummies(
        pd.DataFrame(
            [
                {"carat": carat, "cut": cut, "color": color, "clarity": clarity}
                for carat in carats
            ]
        ),
        columns=["cut", "color", "clarity"],
        dtype=int,
    ).reindex(columns=model_data["feature_columns"], fill_value=0)


def predict_price(model_data):
    carat = prompt_positive_number("Carat")
    cut = prompt_choice("Cut", CUTS, str.casefold)
    color = prompt_choice("Color", COLORS, str.upper)
    clarity = prompt_choice("Clarity", CLARITIES, str.upper)
    features = build_features(model_data, [carat], cut, color, clarity)
    return model_data["model"].predict(features)[0]


def check_deal(model_data):
    predicted_price = predict_price(model_data)
    asking_price = prompt_positive_number("Seller's asking price")
    difference = asking_price - predicted_price
    percent_difference = difference / predicted_price * 100

    if percent_difference < -10:
        verdict = "Good deal"
    elif percent_difference > 10:
        verdict = "Overpriced"
    else:
        verdict = "Fair"

    print(f"Predicted price: ${predicted_price:,.2f}")
    print(f"Asking price: ${asking_price:,.2f}")
    print(
        f"Difference (asking - predicted): ${difference:,.2f} "
        f"({percent_difference:+.2f}%)"
    )
    print(f"Verdict: {verdict}")


def show_prediction(model_data):
    price = predict_price(model_data)
    print(f"Predicted price: ${price:,.2f}")


def find_budget_diamond(model_data):
    cut = prompt_choice("Cut", CUTS, str.casefold)
    color = prompt_choice("Color", COLORS, str.upper)
    clarity = prompt_choice("Clarity", CLARITIES, str.upper)
    budget = prompt_budget()

    carats = [step / 100 for step in range(20, 501)]
    features = build_features(model_data, carats, cut, color, clarity)
    prices = model_data["model"].predict(features)

    for carat, price in reversed(list(zip(carats, prices))):
        if price <= budget:
            print(f"Largest affordable carat: {carat:.2f}")
            print(f"Predicted price: ${price:,.2f}")
            return

    print(
        f"Sorry, even a 0.20-carat diamond is predicted to cost "
        f"${prices[0]:,.2f}, which is above your budget of ${budget:,.2f}."
    )


def main():
    model_path = Path(__file__).with_name("model.joblib")
    model_data = joblib.load(model_path)

    while True:
        print("\nDiamond Price Predictor")
        print("1. Predict diamond price")
        print("2. Check if an asking price is fair")
        print("3. Find the largest diamond within my budget")
        print("4. Exit")
        choice = input("Choose an option (1-4): ").strip()

        if choice == "1":
            show_prediction(model_data)
        elif choice == "2":
            check_deal(model_data)
        elif choice == "3":
            find_budget_diamond(model_data)
        elif choice == "4":
            print("Goodbye.")
            break
        else:
            print("Please choose 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
