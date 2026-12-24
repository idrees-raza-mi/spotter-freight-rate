import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def small_loads() -> pd.DataFrame:
    """A small fake dataset with the same columns as train_test.csv."""
    rng = np.random.default_rng(0)
    n = 600
    cities = ["A", "B", "C", "D", "E"]
    pickup = rng.choice(cities, n)
    delivery = rng.choice(cities, n)
    distance = rng.uniform(100, 2000, n).round(1)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], n)
    rpm = 2.0 * (distance / 1000) ** -0.13 * np.where(equipment == "Reefer", 1.12, 1.0) * rng.normal(1, 0.03, n)
    return pd.DataFrame({
        "load_id": [f"TR-{i:06d}" for i in range(1, n + 1)],
        "pickup": pickup,
        "delivery": delivery,
        "distance": distance,
        "equipment": equipment,
        "weight": rng.uniform(10_000, 45_000, n).round(),
        "date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
        "market_index": rng.normal(1.0, 0.1, n),
        "quote_signal": rng.normal(2.0, 0.2, n),
        "posted_rate": (rpm * distance).round(2),
    })
