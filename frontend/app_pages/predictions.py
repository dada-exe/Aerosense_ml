"""Exploration des rapports d'inférence et des images de prédiction."""

from __future__ import annotations

import random

import altair as alt
import pandas as pd
import streamlit as st

from utils.data import (
    CLASS_COLORS,
    SERIES_COLORS,
    prediction_reports,
    read_image_bytes,
)
from utils.formatting import format_int, format_metric, format_percent

reports = prediction_reports()

if not reports:
    st.info(
        "Aucun rapport d'inférence trouvé. Lancez "
        "`python main.py inference run --execute` pour produire des "
        "prédictions dans runs/vision/predictions."
    )
    st.stop()

report_names = [report["name"] for report in reports]
selected_name = st.selectbox(
    "Rapport d'inférence",
    report_names,
    key="prediction_report",
)
report = next(item for item in reports if item["name"] == selected_name)
confidences = report["confidences"]
max_confidence = max(confidences) if confidences else None

with st.container(horizontal=True):
    st.metric(
        "Images analysées",
        format_int(report["images_count"]),
        border=True,
    )
    st.metric(
        "Détections",
        format_int(report["detections_count"]),
        border=True,
    )
    st.metric(
        "Confiance moyenne",
        format_metric(report["mean_confidence"]),
        border=True,
    )
    st.metric(
        "Confiance maximale",
        format_metric(max_confidence),
        border=True,
    )

config = report["config"]
st.caption(
    f"Modèle {report['model_name']} · source {report['source_name']} · "
    f"imgsz {config.get('imgsz', '—')} · conf {config.get('conf', '—')} · "
    f"iou {config.get('iou', '—')} · max_det {config.get('max_det', '—')} · "
    f"{report['created_at']}"
)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Détections par classe")
        if report["class_counts"]:
            class_frame = pd.DataFrame(
                {
                    "Classe": list(report["class_counts"].keys()),
                    "Détections": list(report["class_counts"].values()),
                    "Confiance moyenne": [
                        report["class_mean_confidence"].get(name)
                        for name in report["class_counts"]
                    ],
                }
            )
            palette = [
                CLASS_COLORS.get(name.lower(), CLASS_COLORS["default"])
                for name in class_frame["Classe"]
            ]
            chart = (
                alt.Chart(class_frame)
                .mark_bar(cornerRadius=6)
                .encode(
                    y=alt.Y("Classe:N", sort="-x", title=None),
                    x=alt.X("Détections:Q", title="Détections"),
                    color=alt.Color(
                        "Classe:N",
                        scale=alt.Scale(
                            domain=list(class_frame["Classe"]),
                            range=palette,
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Classe:N"),
                        alt.Tooltip("Détections:Q", format=","),
                        alt.Tooltip("Confiance moyenne:Q", format=".3f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(chart)
        else:
            st.caption("Aucune détection dans ce rapport.")
with right:
    with st.container(border=True):
        st.subheader("Distribution des confiances")
        if confidences:
            bucket_counts = [0] * 10
            for confidence in confidences:
                index = min(9, max(0, int(confidence * 10)))
                bucket_counts[index] += 1
            histogram = pd.DataFrame(
                {
                    "Tranche": [
                        f"{index * 10}–{(index + 1) * 10} %"
                        for index in range(10)
                    ],
                    "Détections": bucket_counts,
                }
            )
            chart = (
                alt.Chart(histogram)
                .mark_bar(cornerRadius=6, color=SERIES_COLORS[0])
                .encode(
                    x=alt.X(
                        "Tranche:N",
                        title=None,
                        sort=[row for row in histogram["Tranche"]],
                        axis=alt.Axis(labelAngle=-35),
                    ),
                    y=alt.Y("Détections:Q", title="Détections"),
                    tooltip=[
                        alt.Tooltip("Tranche:N", title="Confiance"),
                        alt.Tooltip("Détections:Q", format=","),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(chart)
        else:
            st.caption("Aucune confiance disponible.")
        if report["class_mean_confidence"]:
            st.caption(
                "Confiance moyenne par classe : "
                + " · ".join(
                    f"{name} {format_metric(value)}"
                    for name, value in report["class_mean_confidence"].items()
                )
            )

st.space("small")
with st.container(border=True):
    st.subheader("Galerie des prédictions")
    class_options = ["all", *report["class_counts"].keys()]
    with st.container(horizontal=True):
        class_filter = st.segmented_control(
            "Classe",
            class_options,
            default="all",
            format_func=lambda value: "Toutes" if value == "all" else value,
            required=True,
            key="prediction_class",
        ) or "all"
        min_confidence = st.slider(
            "Confiance minimale",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            key="prediction_min_conf",
        )
    with st.container(horizontal=True):
        sample_count = st.slider(
            "Nombre d'images",
            min_value=3,
            max_value=9,
            value=6,
            step=3,
            key="prediction_count",
        )
        seed = int(
            st.number_input(
                "Graine d'affichage",
                min_value=1,
                max_value=9999,
                value=42,
                step=1,
                key="prediction_seed",
            )
        )

    matching: list[tuple[dict, list[dict]]] = []
    for image in report["images"]:
        if not image["rendered_path"]:
            continue
        detections = [
            detection
            for detection in image["detections"]
            if (class_filter == "all" or detection["class_name"] == class_filter)
            and detection["confidence"] is not None
            and detection["confidence"] >= float(min_confidence)
        ]
        if detections:
            matching.append((image, detections))
    matching.sort(
        key=lambda pair: max(
            detection["confidence"] for detection in pair[1]
        ),
        reverse=True,
    )
    count = min(int(sample_count), len(matching))
    if not matching:
        st.info(
            "Aucune prédiction ne correspond aux filtres. Abaissez le seuil "
            "de confiance ou choisissez une autre classe."
        )
    else:
        if len(matching) > count:
            selected_pairs = random.Random(seed).sample(matching, count)
        else:
            selected_pairs = matching
        st.caption(
            f"{format_int(len(matching))} image(s) correspondent aux filtres · "
            f"{count} affichée(s) · "
            f"{format_percent(len(matching) / max(1, report['images_count']))} "
            "des images du rapport"
        )
        columns = st.columns(3)
        for index, (image, detections) in enumerate(selected_pairs):
            with columns[index % 3]:
                with st.container(border=True):
                    image_bytes = read_image_bytes(image["rendered_path"])
                    if image_bytes:
                        st.image(
                            image_bytes,
                            caption=image["name"],
                            width="stretch",
                        )
                    else:
                        st.caption(f"Image indisponible : {image['name']}")
                    summary = " · ".join(
                        f"{detection['class_name']} "
                        f"{format_metric(detection['confidence'], 2)}"
                        for detection in detections[:3]
                    )
                    if len(detections) > 3:
                        summary += f" · +{len(detections) - 3}"
                    st.caption(f"{len(detections)} détection(s) · {summary}")
