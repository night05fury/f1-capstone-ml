"""ReportLab PDF report generation for F1 race simulations."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any

import pandas as pd


def generate_simulation_pdf(
    driver: str,
    constructor: str,
    circuit: str,
    grid: int,
    podium_prob: float,
    mc_mean: float,
    mc_p10: float,
    mc_p90: float,
    expected_pos: int,
    expected_points: float,
    dnf_prob: float,
    strategy_params: dict[str, Any] | None = None,
    grid_table: pd.DataFrame | None = None,
    base_prob: float | None = None,
) -> bytes:
    """Generate a formatted PDF simulation summary using ReportLab.

    Args:
        driver: Driver full name.
        constructor: Constructor team name.
        circuit: Circuit name.
        grid: Starting grid position (1–20).
        podium_prob: Strategy-adjusted podium probability (%).
        mc_mean: Monte Carlo mean podium probability (%).
        mc_p10: Monte Carlo 10th percentile podium probability (%).
        mc_p90: Monte Carlo 90th percentile podium probability (%).
        expected_pos: Expected finishing position.
        expected_points: Expected championship points.
        dnf_prob: Predicted DNF probability (%).
        strategy_params: Optional dict of strategy parameters (weather, tyre, pit, etc.).
        grid_table: Optional DataFrame from ``run_grid_simulation`` with columns
            ``Grid``, ``Base_Prob``, ``Adjusted_Prob``, ``Expected_Pos``, ``Expected_Points``.
        base_prob: Optional raw ML podium probability (%) before strategy adjustment.

    Returns:
        Raw PDF document bytes.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    f1_red = colors.HexColor("#E10600")
    dark_bg = colors.HexColor("#1E1E2E")
    light_row = colors.HexColor("#F5F6FA")

    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "F1Title",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=f1_red,
        spaceAfter=6,
        alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "F1Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.grey,
        spaceAfter=16,
        alignment=1,
    )
    section_style = ParagraphStyle(
        "F1Section",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=dark_bg,
        spaceBefore=12,
        spaceAfter=6,
    )
    footer_style = ParagraphStyle(
        "F1Footer",
        parent=styles["Normal"],
        fontSize=8,
        textColor=colors.grey,
        alignment=1,
    )

    elements: list[Any] = [
        Paragraph("F1 Race Intelligence Engine — Simulation Report", title_style),
        Paragraph(
            f"{driver} ({constructor}) at {circuit} • Generated "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            subtitle_style,
        ),
    ]

    # 1. Core Simulation KPIs
    elements.append(Paragraph("Simulation Summary", section_style))
    summary_rows: list[list[str]] = [
        ["Metric", "Value"],
        ["Driver", str(driver)],
        ["Constructor", str(constructor)],
        ["Circuit", str(circuit)],
        ["Starting Grid", f"P{int(grid)}"],
    ]
    if base_prob is not None:
        summary_rows.append(["ML Base Podium Probability", f"{float(base_prob):.1f}%"])
    summary_rows.extend(
        [
            ["Adjusted Podium Probability", f"{float(podium_prob):.1f}%"],
            ["Monte Carlo Mean (P10 – P90)", f"{float(mc_mean):.1f}% ({float(mc_p10):.1f}% – {float(mc_p90):.1f}%)"],
            ["Expected Finish Position", f"P{int(expected_pos)}"],
            ["Expected Championship Points", f"{float(expected_points):.1f}"],
            ["Predicted DNF Probability", f"{float(dnf_prob):.1f}%"],
        ]
    )

    summary_table = Table(summary_rows, colWidths=[3.0 * inch, 3.5 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), f1_red),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_row]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(summary_table)

    # 2. Strategy Parameters
    if strategy_params:
        elements.append(Spacer(1, 0.15 * inch))
        elements.append(Paragraph("Strategy Parameters", section_style))
        param_rows: list[list[str]] = [["Parameter", "Configured Value"]]
        for key, val in strategy_params.items():
            param_rows.append([str(key), str(val)])

        param_table = Table(param_rows, colWidths=[3.0 * inch, 3.5 * inch])
        param_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), dark_bg),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 10),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_row]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(param_table)

    # 3. Grid Sweep Table
    if grid_table is not None and not grid_table.empty:
        elements.append(Spacer(1, 0.15 * inch))
        elements.append(Paragraph("Grid Position Sweep (P1 – P20)", section_style))

        expected_cols = ["Grid", "Base_Prob", "Adjusted_Prob", "Expected_Pos", "Expected_Points"]
        available_cols = [c for c in expected_cols if c in grid_table.columns]
        if available_cols:
            header_labels = {
                "Grid": "Grid",
                "Base_Prob": "Base Prob (%)",
                "Adjusted_Prob": "Adjusted Prob (%)",
                "Expected_Pos": "Exp. Pos",
                "Expected_Points": "Exp. Pts",
            }
            table_rows: list[list[str]] = [[header_labels[c] for c in available_cols]]
            for _, row in grid_table.iterrows():
                formatted: list[str] = []
                for col in available_cols:
                    val = row[col]
                    if col in ("Grid", "Expected_Pos"):
                        formatted.append(f"P{int(val)}")
                    elif col in ("Base_Prob", "Adjusted_Prob"):
                        formatted.append(f"{float(val):.1f}%")
                    else:
                        formatted.append(f"{float(val):.1f}")
                table_rows.append(formatted)

            col_width = 6.5 * inch / len(available_cols)
            sweep_table = Table(table_rows, colWidths=[col_width] * len(available_cols))
            sweep_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), dark_bg),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_row]),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ]
                )
            )
            elements.append(sweep_table)

    elements.append(Spacer(1, 0.25 * inch))
    elements.append(
        Paragraph("Generated by F1 Race Intelligence Engine • Modern Era Analytics", footer_style)
    )

    doc.build(elements)
    return pdf_buffer.getvalue()
