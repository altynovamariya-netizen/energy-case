"""Трансформер для флагов резких скачков влажности (душ, готовка).

Порог «резкого скачка» — квантиль роста влажности. Он считается в fit
только по обучающим данным и затем применяется к любым данным в transform.
Внутри sklearn Pipeline это значит: в каждом фолде кросс-валидации порог
считается по обучающей части фолда, а при финальном обучении — по train,
и к test применяется порог из train. Так нет утечки из валидации и test.

Использование в ноутбуке из папки notebooks/:

    from spike_flagger import SpikeFlagger
    model = make_pipeline(SpikeFlagger(), StandardScaler(), Ridge(alpha=...))
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class SpikeFlagger(BaseEstimator, TransformerMixin):
    """Добавляет бинарные флаги: рост за 20 минут выше квантиля, посчитанного в fit.

    Parameters
    ----------
    columns : tuple of str
        Столбцы с ростом влажности (уже посчитанные в предобработке через diff и clip).
    names : tuple of str
        Названия создаваемых флагов, по одному на каждый столбец из columns.
    quantile : float
        Квантиль для порога: 0.98 — флаг у верхних 2% значений роста.
    """

    def __init__(self, columns=("shower_rise_20m", "cooking_hum_rise_20m"),
                 names=("is_shower_spike_20m", "is_cooking_spike_20m"),
                 quantile=0.98):
        self.columns = columns
        self.names = names
        self.quantile = quantile

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SpikeFlagger ожидает pandas.DataFrame с именованными столбцами")
        if len(self.columns) != len(self.names):
            raise ValueError("columns и names должны быть одинаковой длины")
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise KeyError(f"Нет столбцов для расчёта порога: {sorted(missing)}")
        self.thresholds_ = X[list(self.columns)].quantile(self.quantile)
        return self

    def transform(self, X):
        X = X.copy()
        for col, name in zip(self.columns, self.names):
            X[name] = (X[col] > self.thresholds_[col]).astype("int8")
        return X
