"""Exploration du dataset préparé et des contrôles qualité."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data import (
    SPLIT_ORDER,
    annotated_image_bytes,
    dataset_summary,
    quality_summary,
    sample_annotated_images,
)
from utils.formatting import format_int, format_percent, split_label

summary = dataset_summary()
quality = quality_summary()

with st.container(horizontal=True):
    st.metric(
        "Images",
        format_int(summary["total_images"]),
        border=True,
        help="Images du dataset préparé (v2 gelé).",
    )
    st.metric(
        "Groupes",
        format_int(summary["total_groups"]),
        border=True,
        help="Groupes physiques / quasi-doublons.",
    )
    st.metric(
        "Annotations",
        format_int(summary["total_boxes"]),
        border=True,
        help="Boîtes englobantes YOLO au total.",
    )
    st.metric(
        "Labels vides",
        format_int(summary["empty_labels"]),
        border=True,
        help="Images sans aucune boîte annotée.",
    )

st.space("small")
left, right = st.columns([1.35, 1])
with left:
    with st.container(border=True):
        st.subheader("Composition par split")
        split_rows = []
        for split, stats in summary["splits"].items():
            row = {
                "Split": split_label(split),
                "Images": stats["images"],
                "Part": stats["ratio"],
                "Groupes": stats["groups"],
                "Boîtes": stats["boxes"],
                "Labels vides": stats["empty"],
            }
            for class_name in summary["classes"]:
                row[class_name] = stats["classes"].get(class_name, 0)
            split_rows.append(row)
        if split_rows:
            frame = pd.DataFrame(split_rows)
            column_config = {
                "Images": st.column_config.NumberColumn("Images", format="%d"),
                "Part": st.column_config.NumberColumn("Part", format="percent"),
                "Groupes": st.column_config.NumberColumn("Groupes", format="%d"),
                "Boîtes": st.column_config.NumberColumn("Boîtes", format="%d"),
                "Labels vides": st.column_config.NumberColumn(
                    "Labels vides", format="%d"
                ),
            }
            for class_name in summary["classes"]:
                column_config[class_name] = st.column_config.NumberColumn(
                    class_name, format="%d"
                )
            st.dataframe(frame, hide_index=True, column_config=column_config)
        else:
            st.caption("Aucun split trouvé dans le dataset.")
        st.caption(
            f"{format_int(summary['total_images'])} images · "
            f"{format_int(summary['total_boxes'])} boîtes · "
            f"{format_int(summary['empty_labels'])} labels vides"
        )
with right:
    with st.container(border=True):
        st.subheader("Contrôles qualité")
        audit = quality.get("audit")
        if audit and audit["is_valid"]:
            st.badge(
                "Audit dataset valide",
                icon=":material/verified:",
                color="green",
            )
        elif audit:
            st.badge(
                "Audit dataset en erreur",
                icon=":material/error:",
                color="red",
            )
        else:
            st.badge("Audit non exécuté", icon=":material/schedule:", color="gray")
        grouping = quality.get("grouping")
        if grouping:
            if grouping["conflicts_error"] == 0:
                st.badge(
                    "Aucun conflit de groupe bloquant",
                    icon=":material/check_circle:",
                    color="green",
                )
            else:
                st.badge(
                    f"{format_int(grouping['conflicts_error'])} conflit(s) bloquant(s)",
                    icon=":material/error:",
                    color="red",
                )
            st.caption(
                f"{format_int(grouping['review_items'])} groupe(s) à revoir · "
                f"{format_int(grouping['source_groups_crossing_splits'])} "
                "groupe(s) source à cheval sur plusieurs splits"
            )
        review = quality.get("review")
        if review:
            with st.container(horizontal=True):
                st.metric(
                    "File de revue",
                    format_int(review["total_items"]),
                    border=True,
                )
                st.metric(
                    "Anomalies géométriques",
                    format_int(review["geometric_anomalies"]),
                    border=True,
                )
            st.caption(
                f"{format_int(review['images_scanned'])} images analysées · "
                f"{format_int(review['empty_labels'])} labels vides"
            )
        if quality.get("anomalies_count") is not None:
            st.caption(
                f"Anomalies d'annotation exportées : "
                f"{format_int(quality['anomalies_count'])}"
            )

st.space("small")
with st.container(border=True):
    st.subheader("Explorer les images annotées")
    available_splits = [
        split for split in SPLIT_ORDER if split in summary["splits"]
    ] or list(SPLIT_ORDER)
    with st.container(horizontal=True):
        split = st.segmented_control(
            "Split",
            available_splits,
            default=available_splits[0],
            format_func=split_label,
            required=True,
            key="dataset_split",
        )
        class_options = ["all", *summary["classes"], "empty"]
        class_filter = st.segmented_control(
            "Classe",
            class_options,
            default="all",
            format_func=lambda value: {
                "all": "Toutes",
                "empty": "Sans annotation",
            }.get(value, value),
            required=True,
            key="dataset_class",
        )
    with st.container(horizontal=True):
        sample_count = st.slider(
            "Nombre d'images",
            min_value=3,
            max_value=9,
            value=6,
            step=3,
            key="dataset_count",
        )
        seed = int(
            st.number_input(
                "Graine d'échantillonnage",
                min_value=1,
                max_value=9999,
                value=42,
                step=1,
                key="dataset_seed",
            )
        )
    active_split = split or available_splits[0]
    active_class = class_filter or "all"
    records = sample_annotated_images(
        active_split,
        active_class,
        int(sample_count),
        seed,
    )
    if not records:
        st.info(
            "Aucune image ne correspond aux filtres sélectionnés. "
            "Vérifiez que le manifeste de split est présent."
        )
    else:
        st.caption(
            f"{len(records)} image(s) affichée(s) sur "
            f"{format_int(summary['splits'].get(active_split, {}).get('images', 0))} "
            f"du split {split_label(active_split).lower()}."
        )
        columns = st.columns(3)
        for index, record in enumerate(records):
            with columns[index % 3]:
                with st.container(border=True):
                    image_bytes = annotated_image_bytes(
                        record["image_path"],
                        record["label_path"],
                        tuple(summary["classes"]),
                    )
                    if image_bytes:
                        st.image(
                            image_bytes,
                            caption=record["image_name"],
                            width="stretch",
                        )
                    else:
                        st.caption(
                            f"Image indisponible : {record['image_name']}"
                        )
                    counts = " · ".join(
                        f"{name} {count}"
                        for name, count in record["class_counts"].items()
                        if count
                    )
                    details = counts or "aucune boîte"
                    st.caption(
                        f"{split_label(record['split'])} · {details} · "
                        f"{record['group_id'] or 'sans groupe'}"
                    )
