"""Vue d'ensemble AeroSense ML."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from utils.data import (
    CLASS_COLORS,
    SERIES_COLORS,
    dataset_summary,
    evaluation_reports,
    prediction_reports,
    quality_summary,
    service_health,
    training_runs,
)
from utils.formatting import (
    format_int,
    format_metric,
    format_percent,
    split_label,
)


def _split_chart(summary: dict) -> alt.Chart | None:
    rows = [
        {
            "Split": split_label(split),
            "Images": stats["images"],
            "Part": stats["ratio"],
            "Groupes": stats["groups"],
        }
        for split, stats in summary["splits"].items()
    ]
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    order = [split_label(split) for split in summary["split_order"]]
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadius=6)
        .encode(
            x=alt.X("Split:N", sort=order, title=None),
            y=alt.Y("Images:Q", title="Images"),
            color=alt.Color(
                "Split:N",
                scale=alt.Scale(
                    domain=order,
                    range=list(SERIES_COLORS[: len(order)]),
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Split:N"),
                alt.Tooltip("Images:Q", format=","),
                alt.Tooltip("Groupes:Q", format=","),
                alt.Tooltip("Part:Q", format=".1%"),
            ],
        )
        .properties(height=270)
    )


def _classes_chart(summary: dict) -> alt.Chart | None:
    counts = summary["class_counts"]
    if not counts:
        return None
    frame = pd.DataFrame(
        {"Classe": list(counts.keys()), "Annotations": list(counts.values())}
    )
    palette = [
        CLASS_COLORS.get(name.lower(), CLASS_COLORS["default"])
        for name in frame["Classe"]
    ]
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadius=6)
        .encode(
            y=alt.Y("Classe:N", sort="-x", title=None),
            x=alt.X("Annotations:Q", title="Boîtes annotées"),
            color=alt.Color(
                "Classe:N",
                scale=alt.Scale(
                    domain=list(frame["Classe"]), range=palette
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Classe:N"),
                alt.Tooltip("Annotations:Q", format=","),
            ],
        )
        .properties(height=270)
    )


summary = dataset_summary()
quality = quality_summary()
runs = training_runs()
evaluations = evaluation_reports()
predictions = prediction_reports()

with st.container(horizontal=True):
    st.badge("Prototype de recherche", icon=":material/science:", color="blue")
    st.badge(
        f"Dataset {summary['version']}",
        icon=":material/dataset:",
        color="green" if summary["manifest_available"] else "gray",
    )
    st.badge(
        f"{len(summary['classes'])} classes",
        icon=":material/label:",
        color="violet",
    )
    if runs:
        st.badge(
            f"{len(runs)} modèle(s) entraîné(s)",
            icon=":material/model_training:",
            color="blue",
        )

best_run = max(
    (run for run in runs if run["map50_95"] is not None),
    key=lambda run: run["map50_95"],
    default=None,
)
total_detections = sum(
    report["detections_count"] for report in predictions
)

with st.container(horizontal=True):
    st.metric(
        "Images",
        format_int(summary["total_images"]),
        border=True,
        help="Images indexées dans le manifeste du dataset gelé.",
    )
    st.metric(
        "Groupes",
        format_int(summary["total_groups"]),
        border=True,
        help="Groupes physiques / quasi-doublons sans fuite entre splits.",
    )
    st.metric(
        "Annotations",
        format_int(summary["total_boxes"]),
        border=True,
        help="Boîtes englobantes YOLO (crack + dent).",
    )
    st.metric(
        "Meilleur mAP50-95",
        format_metric(best_run["map50_95"]) if best_run else "—",
        border=True,
        help="Meilleure métrique de validation parmi les entraînements.",
    )
    st.metric(
        "Détections",
        format_int(total_detections),
        border=True,
        help="Détections cumulées sur les rapports d'inférence disponibles.",
    )

st.space("small")
left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Distribution des images par split")
        chart = _split_chart(summary)
        if chart is not None:
            st.altair_chart(chart)
        else:
            st.caption("Aucun manifeste de split disponible.")
        if summary["manifest_available"]:
            st.caption(
                f"{format_int(summary['total_groups'])} groupes · "
                f"{format_int(summary['empty_labels'])} labels vides · "
                f"manifeste reproductible"
            )
with right:
    with st.container(border=True):
        st.subheader("Répartition des annotations")
        chart = _classes_chart(summary)
        if chart is not None:
            st.altair_chart(chart)
        else:
            st.caption("Aucune classe disponible dans data.yaml.")
        st.caption(
            f"{format_int(summary['total_boxes'])} boîtes · "
            f"{format_int(summary['empty_labels'])} images sans annotation"
        )

st.space("small")
services_col, quality_col = st.columns([1.1, 1])
with services_col:
    with st.container(border=True):
        st.subheader("Services de la plateforme")
        if st.button(
            "Actualiser l'état",
            icon=":material/refresh:",
            key="refresh_health",
        ):
            service_health.clear()
        health_items = service_health()
        service_columns = st.columns(len(health_items))
        for column, item in zip(service_columns, health_items):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{item['name']}**")
                    if item["ok"] is True:
                        st.badge("En ligne", icon=":material/check_circle:", color="green")
                    elif item["ok"] is False:
                        st.badge("Hors ligne", icon=":material/error:", color="red")
                    else:
                        st.badge("Non vérifié", icon=":material/schedule:", color="gray")
                    st.caption(f"{item['role']} · {item['detail']}")
with quality_col:
    with st.container(border=True):
        st.subheader("Qualité des données")
        audit = quality.get("audit")
        review = quality.get("review")
        grouping = quality.get("grouping")
        if audit:
            if audit["is_valid"]:
                st.badge(
                    "Audit dataset valide",
                    icon=":material/verified:",
                    color="green",
                )
            else:
                st.badge(
                    "Audit dataset en erreur",
                    icon=":material/error:",
                    color="red",
                )
        else:
            st.badge("Audit non exécuté", icon=":material/schedule:", color="gray")
        with st.container(horizontal=True):
            if review:
                st.metric(
                    "Éléments en revue",
                    format_int(review["total_items"]),
                    border=True,
                )
                st.metric(
                    "Anomalies géométriques",
                    format_int(review["geometric_anomalies"]),
                    border=True,
                )
            if quality.get("anomalies_count") is not None:
                st.metric(
                    "Anomalies détectées",
                    format_int(quality["anomalies_count"]),
                    border=True,
                )
        if grouping:
            st.caption(
                f"Groupes : {format_int(grouping['conflicts_error'])} conflit(s) "
                f"bloquant(s), {format_int(grouping['conflicts_warning'])} "
                f"avertissement(s), {format_int(grouping['review_items'])} "
                f"élément(s) à revoir."
            )
        if summary["manifest_available"]:
            st.caption(
                f"{format_percent(summary['splits'].get('train', {}).get('ratio', 0))} "
                "des images sont affectées au split d'entraînement."
            )

st.space("small")
runs_col, eval_col = st.columns([1.25, 1])
with runs_col:
    with st.container(border=True):
        st.subheader("Derniers entraînements")
        if runs:
            frame = pd.DataFrame(
                [
                    {
                        "Run": run["name"],
                        "Époques": run["epochs_completed"],
                        "mAP50-95": run["map50_95"],
                        "mAP50": run["map50"],
                        "Durée (min)": run["duration_minutes"],
                    }
                    for run in runs[:8]
                ]
            )
            st.dataframe(
                frame,
                hide_index=True,
                column_config={
                    "mAP50-95": st.column_config.NumberColumn(
                        "mAP50-95", format="%.3f"
                    ),
                    "mAP50": st.column_config.NumberColumn(
                        "mAP50", format="%.3f"
                    ),
                    "Durée (min)": st.column_config.NumberColumn(
                        "Durée (min)", format="%.1f"
                    ),
                },
            )
        else:
            st.caption("Aucun entraînement avec results.csv trouvé.")
with eval_col:
    with st.container(border=True):
        st.subheader("Dernière évaluation")
        if evaluations:
            latest = evaluations[0]
            maps = latest["maps"]
            st.caption(
                f"{latest['name']} · split {latest['split']} · "
                f"modèle {latest['model_name']}"
            )
            with st.container(horizontal=True):
                st.metric("mAP50-95", format_metric(maps["map50_95"]), border=True)
                st.metric("mAP50", format_metric(maps["map50"]), border=True)
            with st.container(horizontal=True):
                st.metric("Précision", format_metric(maps["precision"]), border=True)
                st.metric("Rappel", format_metric(maps["recall"]), border=True)
        else:
            st.caption(
                "Aucun rapport d'évaluation JSON trouvé dans "
                "runs/vision/evaluation."
            )

if predictions:
    with st.container(border=True):
        st.subheader("Aperçu des prédictions")
        latest = predictions[0]
        st.caption(
            f"{latest['name']} · {format_int(latest['images_count'])} images · "
            f"{format_int(latest['detections_count'])} détections · "
            f"confiance moyenne {format_metric(latest['mean_confidence'])}"
        )
        sample_images = [
            image
            for image in latest["images"]
            if image["rendered_path"] and image["detections"]
        ][:3]
        columns = st.columns(3)
        for column, image in zip(columns, sample_images):
            with column:
                st.image(
                    image["rendered_path"],
                    caption=f"{image['name']} · {len(image['detections'])} détection(s)",
                    width="stretch",
                )
        if not sample_images:
            st.caption("Les images rendues ne sont pas disponibles pour ce rapport.")
