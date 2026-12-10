"""Categorical Naive Bayes for the four PySimbot actions."""

import csv
from bisect import bisect_right
from collections import Counter
from math import isfinite, log

SENSORS = tuple(f"ir{i}" for i in range(8))
FEATURES = (*SENSORS, "angle")
HISTORY_COLUMNS = (*FEATURES, "turn", "move")

ACTIONS = {"F": (0, 5), "B": (0, -5), "L": (-5, 0), "R": (5, 0)}
ACTION_CODES = {command: label for label, command in ACTIONS.items()}
IR_CODES = "CNMFL"
ANGLE_CODES = "CLRAZB"
FEATURE_CODES = (IR_CODES,) * len(SENSORS) + (ANGLE_CODES,)


def encode_observation(distances, angle):
    """Use the distance and angle bins in the assignment diagram."""
    if len(distances) != len(SENSORS) or any(
        not isfinite(value) or not 0 <= value <= 100 for value in distances
    ):
        raise ValueError("Expected eight IR distances in the range 0 to 100.")
    if not isfinite(angle) or not -180 <= angle <= 180:
        raise ValueError("Expected an angle in the range -180 to 180 degrees.")

    distance_codes = tuple(IR_CODES[bisect_right((10, 25, 50, 75), value)]
                           for value in distances)
    magnitude = abs(angle)
    # PySimbot angles increase clockwise. The 20-degree center spans -10 to +10.
    if magnitude <= 10:
        angle_code = "C"
    elif magnitude <= 45:
        angle_code = "L" if angle < 0 else "R"
    elif magnitude <= 90:
        angle_code = "A" if angle < 0 else "Z"
    else:
        angle_code = "B"
    return (*distance_codes, angle_code)


class NaiveBayes:
    def __init__(self, class_counts, feature_counts):
        self.class_counts = class_counts
        total_rows = sum(class_counts.values())
        self.priors = {action: class_counts[action] / total_rows for action in ACTIONS}
        # Add one to each category count so an unseen value does not zero out a score.
        self.tables = [
            {
                code: {
                    action: (counts[action, code] + 1) / (class_counts[action] + len(codes))
                    for action in ACTIONS
                }
                for code in codes
            }
            for codes, counts in zip(FEATURE_CODES, feature_counts)
        ]

    @classmethod
    def from_csv(cls, path):
        class_counts = Counter()
        feature_counts = [Counter() for _ in FEATURES]
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(HISTORY_COLUMNS):
                raise ValueError(f"{path.name} must have columns {', '.join(HISTORY_COLUMNS)}.")
            for row in reader:
                try:
                    command = (float(row["turn"]), float(row["move"]))
                    action = ACTION_CODES[command]
                    distances = tuple(float(row[name]) for name in SENSORS)
                    codes = encode_observation(distances, float(row["angle"]))
                except KeyError as error:
                    raise ValueError(
                        f"{path.name}, line {reader.line_num}: use only W/A/S/D actions."
                    ) from error
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path.name}, line {reader.line_num}: {error}") from error

                class_counts[action] += 1
                for counts, code in zip(feature_counts, codes):
                    counts[action, code] += 1

        missing = [action for action in ACTIONS if not class_counts[action]]
        if missing:
            raise ValueError(f"Missing examples for {', '.join(missing)}. "
                             "Collect data with W (F), S (B), A (L), and D (R).")
        return cls(class_counts, feature_counts)

    def predict(self, distances, angle):
        codes = encode_observation(distances, angle)
        # Log probabilities preserve the ranking of the Naive Bayes products.
        scores = {
            action: log(self.priors[action]) + sum(
                log(table[code][action]) for table, code in zip(self.tables, codes)
            )
            for action in ACTIONS
        }
        return max(scores, key=scores.get)

    def write_cpt(self, path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("feature", "category", *ACTIONS))
            writer.writerow(("action", "prior", *(self.priors[action] for action in ACTIONS)))
            for feature, table in zip(FEATURES, self.tables):
                for code, probabilities in table.items():
                    writer.writerow((feature, code, *(probabilities[action] for action in ACTIONS)))
