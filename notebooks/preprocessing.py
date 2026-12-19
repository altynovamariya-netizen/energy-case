"""Предобработка сырых данных UCI Appliances Energy для итоговой модели.

Повторяет шаги `02_Preprocessing_final` и перевод лагов в `log1p` из `03_Modeling_final`,
чтобы сохранённую модель можно было применить к сырым данным того же формата,
что `energydata_complete.csv`.

Использование из папки notebooks/:

    import joblib
    from data_loading import load_energy_data

    forecaster = joblib.load("artifacts/extratrees_appliances_model.joblib")
    raw = load_energy_data()                 # или свои сырые строки того же формата
    pred_wh = forecaster.predict(raw)        # прогноз Appliances в Wh, индекс — date

Ограничение: лаги и изменения датчиков считаются по предыдущим строкам, поэтому
на вход нужно подать минимум 144 строки истории (сутки) перед первой строкой,
для которой нужен прогноз. Строки идут с шагом 10 минут без пропусков.
Значение `Appliances` и `lights` в прогнозируемой строке не используется
(может быть пустым): модель берёт только их прошлые значения.
"""

import numpy as np
import pandas as pd

# Шумовые и слабые признаки, удалённые в 02_Preprocessing_final
NOISE_COLS = ["rv1", "rv2", "Press_mm_hg", "Windspeed", "Visibility", "Tdewpoint"]

# Датчики температуры в комнатах для агрегатов (без уличного T6)
INDOOR_TEMPERATURE_COLS = [f"T{i}" for i in [1, 2, 3, 4, 5, 7, 8, 9]]

# Лаги потребления, которые в 03_Modeling_final переводятся в log1p
APPLIANCES_LAG_COLS = [
    "Appliances_lag_1",
    "Appliances_lag_2",
    "Appliances_lag_3",
    "Appliances_lag_144",
]

# Итоговые 21 признак в том же порядке, что в data/processed/*.parquet
FEATURE_COLS = [
    "T_out",
    "RH_out",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "shower_diff_10m",
    "shower_diff_20m",
    "cooking_temp_diff_10m",
    "cooking_hum_diff_10m",
    "cooking_hum_diff_20m",
    "shower_rise_10m",
    "shower_rise_20m",
    "cooking_hum_rise_20m",
    "indoor_temperature_mean",
    "indoor_temperature_min",
    "indoor_temperature_max",
    "Appliances_lag_1",
    "Appliances_lag_2",
    "Appliances_lag_3",
    "Appliances_lag_144",
    "lights_lag_1",
]

# Сколько строк истории нужно перед первой строкой прогноза (самый длинный лаг)
HISTORY_ROWS = 144

REQUIRED_RAW_COLS = ["date", "Appliances", "lights", "T1", "RH_1", "RH_5", "T_out", "RH_out", *INDOOR_TEMPERATURE_COLS]


def build_features(raw_df, log_lags=True):
    """Сырые строки -> матрица из 21 признака с индексом date.

    log_lags=True переводит лаги потребления в log1p, как при обучении модели
    (для таблиц из 02_Preprocessing_final, где лаги в Wh, — False).
    Строки без полной истории (первые HISTORY_ROWS) отбрасываются.
    """
    missing = set(REQUIRED_RAW_COLS) - set(raw_df.columns)
    if missing:
        raise KeyError(f"В сырых данных нет столбцов: {sorted(missing)}")

    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    steps = df["date"].diff().dropna()
    if not (steps == pd.Timedelta(minutes=10)).all():
        raise ValueError("Строки должны идти подряд с шагом 10 минут без пропусков")

    # Время: флаг выходного и циклическое кодирование часа
    hour = df["date"].dt.hour
    df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype("int8")
    df["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    df["cos_hour"] = np.cos(2 * np.pi * hour / 24)

    # События: изменения влажности в ванной (душ) и температуры/влажности на кухне (готовка)
    df["shower_diff_10m"] = df["RH_5"].diff(1)
    df["shower_diff_20m"] = df["RH_5"].diff(2)
    df["cooking_temp_diff_10m"] = df["T1"].diff(1)
    df["cooking_hum_diff_10m"] = df["RH_1"].diff(1)
    df["cooking_hum_diff_20m"] = df["RH_1"].diff(2)
    df["shower_rise_10m"] = df["shower_diff_10m"].clip(lower=0)
    df["shower_rise_20m"] = df["shower_diff_20m"].clip(lower=0)
    df["cooking_hum_rise_20m"] = df["cooking_hum_diff_20m"].clip(lower=0)

    # Агрегаты температуры по дому
    df["indoor_temperature_mean"] = df[INDOOR_TEMPERATURE_COLS].mean(axis=1)
    df["indoor_temperature_min"] = df[INDOOR_TEMPERATURE_COLS].min(axis=1)
    df["indoor_temperature_max"] = df[INDOOR_TEMPERATURE_COLS].max(axis=1)

    # Лаги потребления и освещения: только прошлые значения
    for lag in (1, 2, 3, 144):
        df[f"Appliances_lag_{lag}"] = df["Appliances"].shift(lag)
    df["lights_lag_1"] = df["lights"].shift(1)

    # Пропуски бывают только у строк без полной истории
    X = df.set_index("date")[FEATURE_COLS].dropna()

    if log_lags:
        X[APPLIANCES_LAG_COLS] = np.log1p(X[APPLIANCES_LAG_COLS].clip(lower=0))
    return X


class EnergyForecaster:
    """Итоговая модель вместе с предобработкой: сырые строки -> прогноз Appliances в Wh."""

    def __init__(self, model, feature_cols=FEATURE_COLS):
        self.model = model
        self.feature_cols = list(feature_cols)

    def transform(self, raw_df):
        return build_features(raw_df, log_lags=True)[self.feature_cols]

    def predict(self, raw_df):
        X = self.transform(raw_df)
        pred_wh = np.clip(np.expm1(self.model.predict(X)), 0, None)
        return pd.Series(pred_wh, index=X.index, name="Appliances_pred_wh")
