"""Загрузка исходного датасета UCI Appliances Energy Prediction.

Сначала читаем CSV по прямой ссылке UCI. Если сеть или сайт недоступны,
берём локальную копию data/energydata_complete.csv из репозитория.

Использование в ноутбуке из папки notebooks/:

    from data_loading import load_energy_data
    df = load_energy_data()
"""

from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/"
    "energydata_complete.csv"
)
LOCAL_PATH = Path(__file__).resolve().parent.parent / "data" / "energydata_complete.csv"


def load_energy_data(url=DATA_URL, local_path=LOCAL_PATH):
    """Исходные данные с колонкой date в формате datetime, отсортированные по времени."""
    try:
        df = pd.read_csv(url)
        source = url
    except Exception as err:  # нет сети, сайт недоступен и т. п.
        print(f"Не удалось загрузить по URL ({type(err).__name__}), читаем локальную копию.")
        df = pd.read_csv(local_path)
        source = local_path
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values("date").reset_index(drop=True)
    print(f"Загружено {len(df)} строк из {source}")
    return df
