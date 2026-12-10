"""Collect driving examples or run a Naive Bayes robot in PySimbot."""

import argparse
from collections import deque
import csv
import os
from math import dist
from pathlib import Path

from naive_bayes import ACTIONS, ACTION_CODES, HISTORY_COLUMNS, NaiveBayes

PROJECT_DIR = Path(__file__).resolve().parent
ASSIGNMENT_MAP = "assignment_nb"


def load_simulator():
    # The bundled simulator loads its map and theme relative to the working directory.
    os.environ["KIVY_NO_ARGS"] = "1"
    os.chdir(PROJECT_DIR)
    try:
        from kivy.config import Config
        from kivy.metrics import Metrics

        if os.name == "nt":
            # This keyboard-driven app uses the SDL2 window and mouse provider.
            Config.remove_option("input", "wm_pen")
            Config.remove_option("input", "wm_touch")

        from pysimbotlib.core import PySimbotApp, Robot
    except ModuleNotFoundError as error:
        if error.name == "kivy":
            raise ValueError("Install Kivy with: py -3.10 -m pip install -r requirements.txt") from error
        raise

    if not Metrics.dp:
        Metrics.density = 1
    return PySimbotApp, Robot


def collect(history_path):
    App, _ = load_simulator()
    app = App(map=ASSIGNMENT_MAP, enable_wasd_control=True, simulation_forever=True)
    app.title = "PySimbot - WASD training data"

    # Save each tagged observation before PySimbot applies the keyboard action.
    with history_path.open("a+", newline="", encoding="utf-8") as stream:
        stream.seek(0)
        header = next(csv.reader(stream), None)
        stream.seek(0, os.SEEK_END)
        writer = csv.writer(stream)
        if header is None:
            writer.writerow(HISTORY_COLUMNS)
            stream.flush()
        elif not header or [header[0].removeprefix("\ufeff"), *header[1:]] != list(HISTORY_COLUMNS):
            raise ValueError(f"Unexpected CSV header in {history_path}.")
        else:
            # Existing CSV files may end at the last value without a line break.
            with history_path.open("rb") as existing:
                existing.seek(-1, os.SEEK_END)
                if existing.read(1) not in (b"\r", b"\n"):
                    stream.write("\n")

        def record_action(robot, turn, move):
            if (turn, move) in ACTION_CODES:
                writer.writerow((*robot.distance(), robot.smell(), turn, move))
                stream.flush()

        app.simbot.add_history = record_action
        print(f"Saving to {history_path}", flush=True)
        print("W = forward, A = left, S = backward, D = right. Close the window to finish.",
              flush=True)
        app.run()


def robot_type(robot_base, model, recovery_factory=None):
    class NaiveBayesRobot(robot_base):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.recovery = recovery_factory() if recovery_factory is not None else None
            self.recent_positions = deque(maxlen=32)
            self.recovering = False
            self.ticks_without_food = 0
            self.last_food_count = 0

        def update(self):
            distances = self.distance()
            angle = self.smell()
            action = model.predict(distances, angle)
            if self.recovery is not None:
                position = tuple(self.pos)
                if self.eat_count != self.last_food_count:
                    self.last_food_count = self.eat_count
                    self.ticks_without_food = 0
                    self.recent_positions.clear()
                    self.recovering = False
                self.recent_positions.append(position)
                self.ticks_without_food += 1
                stalled = (
                    len(self.recent_positions) == self.recent_positions.maxlen
                    and all(dist(position, previous) < 12 for previous in self.recent_positions)
                )
                requested_move = ACTIONS[action][1]
                blocked = requested_move != 0 and not self.recovery.can_move(self, requested_move)
                if self.stuck or blocked or stalled or self.ticks_without_food >= 240:
                    self.recovering = True
                if self.recovering:
                    action = self.recovery.choose_action(self, distances)

            turn, move = ACTIONS[action]
            if turn:
                self.turn(turn)
            # PySimbot checks food overlap in move(), even when the move is zero.
            self.move(move)

    return NaiveBayesRobot


def run_robot(model, recover=False):
    App, Robot = load_simulator()

    recovery_factory = None
    if recover:
        from route_recovery import RouteRecovery
        recovery_factory = RouteRecovery
        print("Demo recovery enabled. Use 'run' alone for strict Naive Bayes.", flush=True)


    def report(simbot):
        robot = simbot.robots[0]
        print(f"Round {simbot.simulation_count}: food eaten = {robot.eat_count}, "
              f"collisions = {robot.collision_count}", flush=True)

    app = App(map=ASSIGNMENT_MAP, robot_cls=robot_type(Robot, model, recovery_factory), interval=1 / 60, max_tick=1200,
              simulation_forever=True, customfn_after_simulation=report)
    app.title = "PySimbot - Naive Bayes robot"
    app.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "train", "run"),
                        help="Collect WASD data, export the CPT, or train and run the robot.")
    parser.add_argument("--history", type=Path, default=PROJECT_DIR / "history_all.csv",
                        help="Training data CSV (default: history_all.csv in the project).")
    parser.add_argument("--recover", action="store_true",
                        help="In run mode, help the robot escape stalls for demos.")
    args = parser.parse_args()
    if args.recover and args.mode != "run":
        parser.error("--recover only applies to run")
    history_path = args.history.resolve()
    cpt_path = PROJECT_DIR / "cpt.csv"
    try:
        if args.mode == "collect":
            collect(history_path)
            return

        if history_path == cpt_path.resolve():
            raise ValueError("Use a training CSV other than cpt.csv, which stores model output.")
        if not history_path.is_file():
            raise ValueError(f"{history_path} was not found. Run 'assignment7.py collect' first.")
        model = NaiveBayes.from_csv(history_path)
        counts = ", ".join(f"{action}={model.class_counts[action]}" for action in ACTIONS)
        print(f"Training examples: {counts}", flush=True)
        model.write_cpt(cpt_path)
        print(f"Saved conditional probability tables to {cpt_path}", flush=True)
        if args.mode == "run":
            run_robot(model, recover=args.recover)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
