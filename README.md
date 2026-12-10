# AML Assignment 07 - Naive Bayes PyNBSimbot

A categorical Naive Bayes controller for PySimbot. It learns conditional
probability tables from eight IR distances, a food direction, and four
actions. Each simulation tick selects the most likely action.

## Run locally

Use Python 3.10 on Windows and open a terminal in this folder.

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 assignment7.py collect
```

Drive with **W** (forward), **A** (left), **S** (reverse), and **D** (right).
Include all four actions in your recording. Close the simulator to finish.
The recorder appends to `history_all.csv`.

```powershell
py -3.10 assignment7.py run
```

The program reads `history_all.csv`, writes `cpt.csv`, and opens the
assignment map. Use `--history path/to/data.csv` to select a different CSV
with columns `ir0` through `ir7`, `angle`, `turn`, and `move`.

Use `py -3.10 assignment7.py train` to export the tables without opening the
simulator. The optional `run --recover` demo mode uses the map to recover
from stalls or blocked movement. Run without that flag to evaluate the
Naive Bayes controller alone.

## Simulator

The bundled simulator is based on [PySimbot](https://github.com/jetstreamc/PySimbot).
The course's PyNBSimbot map is in `pysimbotlib/maps/assignment_nb.kv`.
The simulator's food initializer was adjusted to clear pre-existing food
widgets before spawning food for a new round. See [the PySimbot license](LICENSE-PySimbot).
