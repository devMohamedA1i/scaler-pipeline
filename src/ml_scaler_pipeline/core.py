"""Serializable pure-Python feature scalers and pipelines."""

from __future__ import annotations

import json
import math
import statistics


def _column_stats(matrix):
    columns = list(zip(*matrix, strict=True)) if matrix else []
    return columns


def _quantile(values, q):
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


class _BaseScaler:
    kind = "base"

    def fit(self, matrix):
        self.columns_ = [list(map(float, col)) for col in _column_stats(matrix)]
        self.params_ = self._fit_params()
        return self

    def _fit_params(self):
        raise NotImplementedError

    def _params_for(self, col):
        return self.params_[col]

    def transform(self, matrix):
        out = []
        for row in matrix or []:
            out.append([self._apply(float(v), j, forward=True) for j, v in enumerate(row)])
        return out

    def inverse_transform(self, matrix):
        return [
            [self._apply(float(v), j, forward=False) for j, v in enumerate(row)]
            for row in matrix or []
        ]

    def _apply(self, value, col, forward):
        center, scale = self._params_for(col)
        if forward:
            return self.after((self.before(value, col) - center) / scale, col)
        return self.before_inverse(self.after_inverse(value, col) * scale + center, col)

    def before(self, x, col):
        return x

    def after(self, x, col):
        return x

    def after_inverse(self, x, col):
        return x

    def before_inverse(self, x, col):
        return x

    def to_dict(self):
        return {"kind": self.kind, "params": [list(p) for p in self.params_]}

    @classmethod
    def from_dict(cls, data):
        mapping = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler,
            "log1p": Log1pScaler,
        }
        obj = mapping[data["kind"]]()
        obj.params_ = [tuple(p) for p in data["params"]]
        return obj

    def to_json(self):
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))


class StandardScaler(_BaseScaler):
    kind = "standard"

    def _fit_params(self):
        return [
            (
                statistics.fmean(col),
                statistics.pstdev(col) if len(col) > 1 and statistics.pstdev(col) else 1.0,
            )
            for col in self.columns_
        ]


class MinMaxScaler(_BaseScaler):
    kind = "minmax"

    def __init__(self, feature_range=(0.0, 1.0)):
        self.feature_range = feature_range

    def _fit_params(self):
        out = []
        low, high = self.feature_range
        for col in self.columns_:
            mn, mx = min(col), max(col)
            scale = (high - low) / (mx - mn) if mx != mn else 1.0
            out.append((mn, scale))
        return out

    def _apply(self, value, col, forward):
        mn, scale = self._params_for(col)
        low, high = self.feature_range
        if forward:
            return low + (value - mn) * scale
        return mn + (value - low) / scale if scale else value


class RobustScaler(_BaseScaler):
    kind = "robust"

    def _fit_params(self):
        out = []
        for col in self.columns_:
            q1 = _quantile(col, 0.25)
            median = _quantile(col, 0.5)
            q3 = _quantile(col, 0.75)
            iqr = q3 - q1 or 1.0
            out.append((median, iqr))
        return out


class Log1pScaler(_BaseScaler):
    kind = "log1p"

    def _fit_params(self):
        out = []
        for col in self.columns_:
            transformed = [math.log1p(v) for v in col]
            out.append((statistics.fmean(transformed), statistics.pstdev(transformed) or 1.0))
        return out

    def before(self, x, col):
        return math.log1p(x)

    def before_inverse(self, x, col):
        return math.expm1(x)


class Pipeline:
    def __init__(self, steps):
        self.steps = list(steps or [])

    def fit(self, matrix):
        current = matrix
        for step in self.steps:
            step.fit(current)
            current = step.transform(current)
        return self

    def transform(self, matrix):
        current = matrix
        for step in self.steps:
            current = step.transform(current)
        return current

    def inverse_transform(self, matrix):
        current = matrix
        for step in reversed(self.steps):
            current = step.inverse_transform(current)
        return current

    def fit_transform(self, matrix):
        self.fit(matrix)
        return self.transform(matrix)
