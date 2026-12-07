"""Forecast the bike rentals of one hour from the command line, with the trained model.

Run from the repository root, after `python -m src.train`:
    python -m src.predict --day fri --hour 8 --weather rain --temp 12
    python -m src.predict --day sun --hour 15 --weather clear --temp 25 --month 5
"""

import argparse
import sys

import joblib

from src.features import read_rows
from src.train import MODEL_PATH, load_config, split_by_time

DAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]  # weekday 0 = Sunday, as in the data
WEATHER = {"clear": 1, "cloudy": 2, "rain": 3, "storm": 4}


def typical_conditions(train_rows):
    """What a forecast assumes for the inputs nobody gives it: the newest year in the data and the
    average humidity and wind of the training hours."""
    return {
        "year": max(row["year"] for row in train_rows),
        "humidity": sum(row["humidity"] for row in train_rows) / len(train_rows),
        "wind": sum(row["wind"] for row in train_rows) / len(train_rows),
    }


def make_hour(day, hour, month, weather, temp, holiday, typical):
    """One hour, in the same shape as a row of data/bike_hours.csv."""
    weekday = DAYS.index(day)
    return {
        **typical,
        "weekday": weekday,
        "working_day": int(1 <= weekday <= 5 and not holiday),
        "holiday": int(holiday),
        "hour": hour,
        "month": month,
        "weather": WEATHER[weather],
        "temp_c": temp,
    }


def main():
    parser = argparse.ArgumentParser(description="Forecast the bike rentals of one hour.")
    parser.add_argument("--day", choices=DAYS, required=True)
    parser.add_argument("--hour", type=int, choices=range(24), required=True, metavar="0-23")
    parser.add_argument("--weather", choices=WEATHER, default="clear")
    parser.add_argument("--temp", type=float, default=20.0, help="temperature in °C (default 20)")
    parser.add_argument("--month", type=int, choices=range(1, 13), default=6, metavar="1-12",
                        help="default 6 (June)")
    parser.add_argument("--holiday", action="store_true", help="the day is a public holiday")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_rows, _ = split_by_time(read_rows(cfg["data"]["path"]), cfg["data"]["test_share"])
    hour = make_hour(args.day, args.hour, args.month, args.weather, args.temp, args.holiday,
                     typical_conditions(train_rows))
    if not MODEL_PATH.exists():
        sys.exit(f"No trained model in {MODEL_PATH}: run python -m src.train first.")
    bikes = joblib.load(MODEL_PATH).predict([hour])[0]
    print(f"{args.day.capitalize()} {args.hour:02d}:00, month {args.month}, {args.weather}, {args.temp:g} °C: "
          f"about {bikes:.0f} bikes")


if __name__ == "__main__":
    main()
