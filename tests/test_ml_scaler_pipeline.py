import json
import math

from ml_scaler_pipeline import Log1pScaler, MinMaxScaler, Pipeline, RobustScaler, StandardScaler
from ml_scaler_pipeline.cli import main

MATRIX = [[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]


def assert_close_matrix(a, b):
    for row_a, row_b in zip(a, b, strict=True):
        for x, y in zip(row_a, row_b, strict=True):
            assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def test_standard_and_inverse():
    scaler = StandardScaler().fit(MATRIX)
    out = scaler.transform(MATRIX)
    assert math.isclose(out[1][0], 0.0, abs_tol=1e-9)
    assert out[0][0] < 0 < out[2][0]
    assert_close_matrix(scaler.inverse_transform(out), MATRIX)


def test_minmax_robust_log():
    mm = MinMaxScaler().fit(MATRIX)
    assert mm.transform(MATRIX)[0] == [0.0, 0.0]
    assert mm.transform(MATRIX)[-1] == [1.0, 1.0]
    robust = RobustScaler().fit(MATRIX)
    assert math.isclose(robust.transform(MATRIX)[1][0], 0.0, abs_tol=1e-9)
    logged = Log1pScaler().fit(MATRIX)
    assert_close_matrix(logged.inverse_transform(logged.transform(MATRIX)), MATRIX)


def test_serialization_and_pipeline():
    scaler = StandardScaler().fit(MATRIX)
    restored = StandardScaler.from_json(scaler.to_json())
    assert restored.transform(MATRIX) == scaler.transform(MATRIX)
    pipe = Pipeline([Log1pScaler(), StandardScaler()]).fit(MATRIX)
    assert_close_matrix(pipe.inverse_transform(pipe.transform(MATRIX)), MATRIX)


def test_cli(tmp_path, capsys):
    matrix = tmp_path / "m.json"
    matrix.write_text(json.dumps(MATRIX))
    assert main([str(matrix), "--scaler", "minmax", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output"][0] == [0.0, 0.0]
