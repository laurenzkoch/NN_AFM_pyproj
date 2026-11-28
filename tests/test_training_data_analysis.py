from pathlib import Path

import pytest
import torch
from matplotlib import font_manager

from src.modules.geometry.parameter_schema import GEOMETRY_INPUT_COLUMNS
from src.modules.plotting import training_data_analysis
from src.modules.plotting.prediction_base import PREDICTION_STYLE


def test_training_data_analysis_writes_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    monkeypatch.setitem(vars(training_data_analysis), "require_arial", lambda: None)
    monkeypatch.setitem(PREDICTION_STYLE, "font.family", "DejaVu Sans")
    columns = GEOMETRY_INPUT_COLUMNS[:3]
    train = torch.ones((2, len(columns)), dtype=torch.float64)
    test = torch.full((1, len(columns)), 2.0, dtype=torch.float64)

    result = training_data_analysis.create_training_data_analysis(
        tmp_path, train, test, columns
    )

    assert result == tmp_path / "result_plots" / "training_data_analysis.pdf"
    with result.open("rb") as pdf:
        assert pdf.read(5) == b"%PDF-"


def test_training_data_analysis_requires_arial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_font(family: str, *, fallback_to_default: bool) -> str:
        assert family == "Arial"
        assert fallback_to_default is False
        raise ValueError("Arial unavailable in this test")

    monkeypatch.setattr(font_manager, "findfont", missing_font)

    with pytest.raises(RuntimeError, match="requires Arial"):
        geometry = torch.ones((1, 2), dtype=torch.float64)
        training_data_analysis.create_training_data_analysis(
            tmp_path, geometry, geometry, ("Airgap", "lambda_1")
        )

    assert not (tmp_path / "result_plots").exists()
