"""Analyse des entraînements YOLO, des évaluations et du suivi d'expériences."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from utils.data import (
    CURVE_METRICS,
    LOSS_CURVES,
    SERIES_COLORS,
    evaluation_reports,
    experiment_records,
    read_image_bytes,
    run_curves,
    training_runs,
)
from utils.formatting import format_duration, format_int, format_metric

runs = training_runs()
evaluations = evaluation_reports()
records = experiment_records()

if not runs and not evaluations:
    st.info(
        "Aucun entraînement ni rapport d'évaluation trouvé. Lancez "
        "`python main.py training run --execute` puis `python main.py "
        "evaluation run --execute`."
    )
    st.stop()

if runs:
    st.header("Entraînements YOLO")
    with st.container(border=True):
        table = pd.DataFrame(
            [
                {
                    "Run": run["name"],
                    "Époques": run["epochs_completed"],
                    "Meilleure époque": run["best_epoch"],
                    "mAP50-95": run["map50_95"],
                    "mAP50": run["map50"],
                    "Précision": run["precision"],
                    "Rappel": run["recall"],
                    "Durée (min)": run["duration_minutes"],
                }
                for run in runs
            ]
        )
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "mAP50-95": st.column_config.NumberColumn(
                    "mAP50-95", format="%.3f"
                ),
                "mAP50": st.column_config.NumberColumn("mAP50", format="%.3f"),
                "Précision": st.column_config.NumberColumn(
                    "Précision", format="%.3f"
                ),
                "Rappel": st.column_config.NumberColumn(
                    "Rappel", format="%.3f"
                ),
                "Durée (min)": st.column_config.NumberColumn(
                    "Durée (min)", format="%.1f"
                ),
            },
        )
        st.caption(
            "Les métriques correspondent à la meilleure époque "
            "(mAP50-95 de validation le plus élevé)."
        )

    run_names = [run["name"] for run in runs]
    selected_name = st.selectbox(
        "Run à analyser",
        run_names,
        key="experiment_run",
    )
    selected = next(run for run in runs if run["name"] == selected_name)

    with st.container(horizontal=True):
        st.metric("Époques", format_int(selected["epochs_completed"]), border=True)
        st.metric(
            "Meilleur mAP50-95",
            format_metric(selected["map50_95"]),
            border=True,
            help=f"Époque {selected['best_epoch']}",
        )
        st.metric(
            "Meilleur mAP50",
            format_metric(selected["map50"]),
            border=True,
        )
        st.metric(
            "Durée",
            format_duration(selected["duration_seconds"]),
            border=True,
        )
    config_bits = [
        f"modèle {selected['model']}" if selected["model"] else None,
        f"batch {selected['batch']}" if selected["batch"] is not None else None,
        f"imgsz {selected['imgsz']}" if selected["imgsz"] is not None else None,
        f"device {selected['device']}" if selected["device"] else None,
        f"optimiseur {selected['optimizer']}" if selected["optimizer"] else None,
        f"seed {selected['seed']}" if selected["seed"] is not None else None,
    ]
    st.caption(" · ".join(bit for bit in config_bits if bit))

    curve_view = st.segmented_control(
        "Courbes affichées",
        ["Métriques", "Pertes"],
        default="Métriques",
        required=True,
        key="experiment_curve_view",
    ) or "Métriques"
    curves = run_curves(selected_name)
    with st.container(border=True):
        if curves.empty:
            st.caption("Courbes indisponibles pour ce run.")
        elif curve_view == "Métriques":
            available = [
                (column, label)
                for column, label in CURVE_METRICS
                if column in curves.columns
            ]
            if not available:
                st.caption("Aucune métrique standard dans results.csv.")
            else:
                long_frame = curves.melt(
                    id_vars=["epoch"],
                    value_vars=[column for column, _ in available],
                    var_name="Métrique",
                    value_name="Score",
                ).dropna(subset=["Score"])
                labels = {column: label for column, label in available}
                long_frame["Métrique"] = long_frame["Métrique"].map(labels)
                metric_order = [label for _, label in available]
                chart = (
                    alt.Chart(long_frame)
                    .mark_line(strokeWidth=2.4, interpolate="monotone")
                    .encode(
                        x=alt.X("epoch:Q", title="Époque"),
                        y=alt.Y("Score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color(
                            "Métrique:N",
                            scale=alt.Scale(
                                domain=metric_order,
                                range=list(SERIES_COLORS[: len(metric_order)]),
                            ),
                            legend=alt.Legend(title=None, orient="top"),
                        ),
                        tooltip=[
                            alt.Tooltip("epoch:Q", title="Époque"),
                            alt.Tooltip("Métrique:N"),
                            alt.Tooltip("Score:Q", format=".4f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart)
        else:
            rows: list[dict[str, object]] = []
            for column, loss_name, dataset_name in LOSS_CURVES:
                if column not in curves.columns:
                    continue
                for _, row in curves.iterrows():
                    value = row[column]
                    if pd.notna(value):
                        rows.append(
                            {
                                "Époque": row["epoch"],
                                "Perte": loss_name,
                                "Jeu": dataset_name,
                                "Valeur": value,
                            }
                        )
            if not rows:
                st.caption("Aucune perte standard dans results.csv.")
            else:
                loss_frame = pd.DataFrame(rows)
                loss_order = []
                for _, label, _ in LOSS_CURVES:
                    if label not in loss_order:
                        loss_order.append(label)
                chart = (
                    alt.Chart(loss_frame)
                    .mark_line(strokeWidth=2.2, interpolate="monotone")
                    .encode(
                        x=alt.X("Époque:Q", title="Époque"),
                        y=alt.Y("Valeur:Q", title="Perte"),
                        color=alt.Color(
                            "Perte:N",
                            scale=alt.Scale(
                                domain=loss_order,
                                range=list(SERIES_COLORS[: len(loss_order)]),
                            ),
                            legend=alt.Legend(title=None, orient="top"),
                        ),
                        strokeDash=alt.StrokeDash(
                            "Jeu:N",
                            legend=alt.Legend(title=None, orient="top"),
                        ),
                        tooltip=[
                            alt.Tooltip("Époque:Q", title="Époque"),
                            alt.Tooltip("Perte:N"),
                            alt.Tooltip("Jeu:N"),
                            alt.Tooltip("Valeur:Q", format=".4f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart)
        st.caption(
            f"{format_int(selected['epochs_completed'])} époques · "
            f"mAP50 final {format_metric(selected['final_map50'])} · "
            f"mAP50-95 final {format_metric(selected['final_map50_95'])}"
        )

if evaluations:
    st.header("Évaluations")
    evaluation_names = [report["name"] for report in evaluations]
    selected_eval_name = st.selectbox(
        "Rapport d'évaluation",
        evaluation_names,
        key="evaluation_report",
    )
    report = next(
        item for item in evaluations if item["name"] == selected_eval_name
    )
    maps = report["maps"]
    with st.container(horizontal=True):
        st.metric("mAP50-95", format_metric(maps["map50_95"]), border=True)
        st.metric("mAP50", format_metric(maps["map50"]), border=True)
        st.metric("Précision", format_metric(maps["precision"]), border=True)
        st.metric("Rappel", format_metric(maps["recall"]), border=True)
    st.caption(
        f"Split {report['split']} · modèle {report['model_name']} · "
        f"empreinte {report['model_sha256'][:12] or '—'} · "
        f"{report['created_at']}"
    )
    if report["warnings"]:
        st.warning(" ".join(report["warnings"]))
    if report["plots"]:
        view = st.segmented_control(
            "Figures",
            ["Confusion", "Courbes", "Exemples"],
            default="Confusion",
            required=True,
            key="evaluation_view",
        ) or "Confusion"
        if view == "Confusion":
            selected_plots = [
                plot for plot in report["plots"] if "confusion" in plot["name"]
            ]
        elif view == "Courbes":
            selected_plots = [
                plot for plot in report["plots"] if "curve" in plot["name"].lower()
            ]
        else:
            selected_plots = [
                plot
                for plot in report["plots"]
                if "confusion" not in plot["name"]
                and "curve" not in plot["name"].lower()
            ]
        if not selected_plots:
            st.caption("Aucune figure dans cette catégorie.")
        else:
            columns = st.columns(2)
            for index, plot in enumerate(selected_plots):
                image_bytes = read_image_bytes(plot["path"])
                with columns[index % 2]:
                    with st.container(border=True):
                        if image_bytes:
                            st.image(
                                image_bytes,
                                caption=plot["label"],
                                width="stretch",
                            )
                        else:
                            st.caption(f"Figure indisponible : {plot['label']}")
    with st.expander("Métriques brutes"):
        st.json(report["metrics_raw"])

if records:
    st.header("Suivi des expériences")
    with st.container(border=True):
        tracking_frame = pd.DataFrame(
            [
                {
                    "Run": record["name"],
                    "Date": record["logged_at"],
                    "Commit": (
                        record["commit"][:8] + (" *" if record["dirty"] else "")
                        if record["commit"]
                        else "—"
                    ),
                    "Branche": record["branch"] or "—",
                    "MLflow": record["mlflow_status"],
                    "mAP50-95": record["best_map50_95"],
                    "Dataset": record["dataset_yaml_sha256"][:10] or "—",
                }
                for record in records
            ]
        )
        st.dataframe(
            tracking_frame,
            hide_index=True,
            column_config={
                "mAP50-95": st.column_config.NumberColumn(
                    "mAP50-95", format="%.3f"
                )
            },
        )
        st.caption(
            "Enregistrements JSON locaux (runs/vision/experiments). "
            "* indique un dépôt Git sale au moment de l'enregistrement."
        )
