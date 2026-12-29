"""Unit tests for f1_engine.reporting PDF generation."""

from __future__ import annotations

import pandas as pd

from f1_engine.reporting import generate_simulation_pdf


def test_generate_simulation_pdf_minimal_and_full() -> None:
    pdf_minimal = generate_simulation_pdf(
        driver="Lewis Hamilton",
        constructor="Mercedes",
        circuit="Silverstone Circuit",
        grid=2,
        podium_prob=74.5,
        mc_mean=74.1,
        mc_p10=64.0,
        mc_p90=84.2,
        expected_pos=2,
        expected_points=18.0,
        dnf_prob=9.5,
    )
    assert isinstance(pdf_minimal, bytes)
    assert len(pdf_minimal) > 100
    assert pdf_minimal.startswith(b"%PDF")

    grid_table = pd.DataFrame(
        {
            "Grid": [1, 2, 3],
            "Base_Prob": [82.0, 71.0, 60.0],
            "Adjusted_Prob": [85.0, 74.5, 63.0],
            "Expected_Pos": [2, 2, 3],
            "Expected_Points": [18.0, 18.0, 15.0],
        }
    )
    pdf_full = generate_simulation_pdf(
        driver="Max Verstappen",
        constructor="Red Bull",
        circuit="Circuit de Spa-Francorchamps",
        grid=1,
        podium_prob=88.0,
        mc_mean=87.6,
        mc_p10=78.0,
        mc_p90=96.5,
        expected_pos=2,
        expected_points=18.0,
        dnf_prob=7.2,
        strategy_params={"Weather": "Dry", "Tyre": "Aggressive", "Pit Crew": 9},
        grid_table=grid_table,
        base_prob=84.0,
    )
    assert isinstance(pdf_full, bytes)
    assert len(pdf_full) > len(pdf_minimal)
    assert pdf_full.startswith(b"%PDF")
