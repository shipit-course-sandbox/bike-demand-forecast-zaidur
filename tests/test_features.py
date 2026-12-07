"""Tests for src/features.py. Run with:  python -m pytest"""

import pytest

from src.features import GROUPS, build_features, features_of, holiday, hour, hour_x_daytype, too_hot, weather


def an_hour(**changes):
    """A typical hour (Friday 6 July 2012, 8 am, clear, 20 °C), with any values changed."""
    row = {"datetime": "2012-07-06 08:00", "year": 2012, "month": 7, "hour": 8, "weekday": 5,
           "working_day": 1, "holiday": 0, "weather": 1, "temp_c": 20.0, "feels_like_c": 21.0,
           "humidity": 60, "wind": 10.0, "casual": 50, "registered": 300, "rentals": 350}
    row.update(changes)
    return row


def test_every_hour_and_day_type_sets_exactly_one_column():
    for h in range(24):
        for working_day in (0, 1):
            features = hour_x_daytype(an_hour(hour=h, working_day=working_day))
            assert sum(features.values()) == 1, f"hour {h}, working_day {working_day}"


def test_working_day_and_day_off_use_different_columns():
    assert hour_x_daytype(an_hour(working_day=1))["hour_08_working"] == 1
    assert hour_x_daytype(an_hour(working_day=0))["hour_08_off"] == 1


def test_holiday_flag():
    assert holiday(an_hour(holiday=1, working_day=0)) == {"holiday": 1.0}
    assert holiday(an_hour(holiday=0, working_day=1)) == {"holiday": 0.0}
    assert holiday(an_hour(holiday=0, working_day=0, weekday=6)) == {"holiday": 0.0}  # a Saturday isn't a holiday


def test_weather_type_and_degrees_celsius():
    features = weather(an_hour(weather=3, temp_c=-4.5))
    assert [features[f"weather_{w}"] for w in (1, 2, 3, 4)] == [0, 0, 1, 0]
    assert features["temp_c"] == -4.5


def test_no_leaky_columns():
    # casual + registered add up to the answer, and nobody knows them before the hour is over.
    # No feature group may use them (or the answer itself).
    for name in GROUPS:
        assert features_of(an_hour(), [name]) == features_of(an_hour(casual=0, registered=0, rentals=0), [name])


def test_unknown_group_is_refused():
    with pytest.raises(ValueError, match="Unknown feature group"):
        features_of(an_hour(), ["wether"])


def test_feature_table_has_one_row_per_hour():
    table = build_features([an_hour(), an_hour(hour=9)], ["hour_x_daytype", "month"])
    assert table.shape == (2, 48 + 12)


def test_december_sets_only_the_december_column():
    features = features_of(an_hour(month=12), ["month"])
    assert features["month_12"] == 1
    assert sum(features.values()) == 1


def test_hour_sets_exactly_one_column():
    for h in range(24):
        ones = sum(hour(an_hour(hour=h)).values())
        assert ones == 1, f"hour {h} sets {ones:g} columns"


def test_hour_columns_run_from_midnight_to_11_pm():
    assert list(hour(an_hour())) == [f"hour_{h:02d}" for h in range(24)]


def test_too_hot_squares_the_temperature():
    assert too_hot(an_hour(temp_c=30.0)) == {"temp_c_squared": 900.0}
