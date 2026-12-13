"""Load the AI4I 2020 Predictive Maintenance dataset (UCI).

If the download fails (no internet), a simulated dataset with the same
columns is generated so the rest of the project still runs.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "ai4i2020.csv"
UCI_URL = ("https://archive.ics.uci.edu/static/public/601/"
           "ai4i+2020+predictive+maintenance+dataset.zip")

FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TARGET = "Machine failure"


def _download() -> pd.DataFrame:
    r = requests.get(UCI_URL, timeout=30)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        return pd.read_csv(z.open(name))


def _simulate(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Synthetic data that follows the same physics-style rules as AI4I."""
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = rng.normal(300, 2, n)
    proc = air + 10 + rng.normal(0, 1, n)
    speed = rng.normal(1540, 180, n).clip(1150, 2900)
    torque = (40 + (1540 - speed) * 0.045 + rng.normal(0, 6, n)).clip(3, 77)
    wear = rng.integers(0, 254, n)
    power = torque * speed * 2 * np.pi / 60
    wear_limit = np.select([types == "L", types == "M"], [11000, 12000], 13000)
    twf = wear >= rng.integers(200, 241, n)
    hdf = ((proc - air) < 8.6) & (speed < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = (wear * torque) > wear_limit
    rnf = rng.random(n) < 0.001
    fail = (twf | hdf | pwf | osf | rnf).astype(int)
    return pd.DataFrame({
        "UDI": np.arange(1, n + 1),
        "Product ID": [f"{t}{i:05d}" for t, i in zip(types, range(n))],
        "Type": types, "Air temperature [K]": air.round(1),
        "Process temperature [K]": proc.round(1),
        "Rotational speed [rpm]": speed.round(0),
        "Torque [Nm]": torque.round(1), "Tool wear [min]": wear,
        TARGET: fail, "TWF": twf.astype(int), "HDF": hdf.astype(int),
        "PWF": pwf.astype(int), "OSF": osf.astype(int), "RNF": rnf.astype(int),
    })


def load_data() -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source) where source is 'uci' or 'simulated'."""
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH), "uci"
    try:
        df = _download()
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(CSV_PATH, index=False)
        return df, "uci"
    except Exception as e:  # no internet, URL changed, etc.
        print(f"[data] Could not download UCI dataset ({e}); using simulated data.")
        return _simulate(), "simulated"
