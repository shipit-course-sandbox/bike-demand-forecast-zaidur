# The data

`bike_hours.csv` holds every hour of 2011 and 2012 of Capital Bikeshare, the bike-share of Washington, D.C.:
17,379 hours, one row per hour, oldest first. A few hours are missing from the original data.

| Column | Meaning |
|---|---|
| `datetime` | the start of the hour, e.g. `2012-07-06 08:00` |
| `weekday` | `0` = Sunday … `6` = Saturday |
| `working_day` | `1` = Monday to Friday and not a holiday |
| `holiday` | `1` = a public holiday |
| `weather` | `1` clear, `2` mist or clouds, `3` light rain or snow, `4` heavy rain, snow or storm |
| `temp_c` | temperature, °C |
| `feels_like_c` | feels-like temperature, °C |
| `humidity` | relative humidity, % |
| `wind` | wind speed (the source doesn't name the unit) |
| `casual` | bikes rented by casual users that hour |
| `registered` | bikes rented by registered users that hour |
| `rentals` | all bikes rented that hour (`casual` + `registered`): what the model forecasts |

Two things to keep in mind:

- `casual` and `registered` are only known once the hour is over, and they add up to the answer. A model that used
  them would look perfect in testing and be useless in real use, so no feature may use them (`tests/test_features.py`
  checks this).
- The weather columns are the weather that actually happened that hour. To forecast tomorrow you would feed in a
  weather forecast instead.

Source: the Bike Sharing dataset in the UCI Machine Learning Repository, doi:10.24432/C5W894 (licence CC BY 4.0).
Credit: Fanaee-T, H. and Gama, J. (2013), "Event labeling combining ensemble detectors and background knowledge",
Progress in Artificial Intelligence, doi:10.1007/s13748-013-0040-3. Columns renamed and converted to °C and % for
this project.

Questions about the data? Ask Alex in the issues tab.
