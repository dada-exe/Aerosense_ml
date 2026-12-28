"""Nouvelle prédiction YOLO par téléversement d'images via l'API backend."""

from __future__ import annotations

import json
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from utils import api
from utils.data import CLASS_COLORS, render_detections
from utils.formatting import (
    format_bytes,
    format_int,
    format_metric,
)

DEFAULT_TYPES = ("jpg", "jpeg", "png", "webp", "bmp")
DEFAULT_MAX_FILES = 8
DEFAULT_MAX_SIZE_BYTES = 10 * 1024 * 1024


@st.cache_data(ttl=30, max_entries=4, show_spinner=False)
def _load_model_info() -> dict[str, Any]:
    return api.get_model_info()


@st.cache_data(ttl=15, max_entries=4, show_spinner=False)
def _load_history(limit: int = 20) -> list[dict[str, Any]]:
    return api.get_prediction_history(limit=limit)


@st.cache_data(ttl=120, max_entries=16, show_spinner=False)
def _load_history_detail(analysis_id: str) -> dict[str, Any]:
    return api.get_prediction_history_detail(analysis_id)


def _clear_result() -> None:
    st.session_state.pop("upload_prediction", None)
    st.session_state.pop("upload_files", None)


def _class_chart(counts: dict[str, int]) -> alt.Chart | None:
    if not counts:
        return None
    frame = pd.DataFrame(
        {
            "Classe": list(counts.keys()),
            "Détections": list(counts.values()),
        }
    )
    palette = [
        CLASS_COLORS.get(str(name).lower(), CLASS_COLORS["default"])
        for name in frame["Classe"]
    ]
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadius=6)
        .encode(
            y=alt.Y("Classe:N", sort="-x", title=None),
            x=alt.X("Détections:Q", title="Détections"),
            color=alt.Color(
                "Classe:N",
                scale=alt.Scale(
                    domain=list(frame["Classe"]), range=palette
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Classe:N"),
                alt.Tooltip("Détections:Q", format=","),
            ],
        )
        .properties(height=240)
    )


def _detections_frame(detections: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for detection in detections:
        bbox = detection.get("bbox_xyxy")
        coords: list[Any] = [None, None, None, None]
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            coords = [round(float(value), 1) for value in bbox[:4]]
        rows.append(
            {
                "Classe": str(detection.get("class_name") or "inconnue"),
                "Confiance": detection.get("confidence"),
                "x1": coords[0],
                "y1": coords[1],
                "x2": coords[2],
                "y2": coords[3],
            }
        )
    return pd.DataFrame(rows)


def _images_frame(images: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Image": str(image.get("filename") or "-"),
                "Détections": int(image.get("detections_count") or 0),
                "Confiance max": image.get("max_confidence"),
                "Durée (ms)": image.get("processing_ms"),
                "Dimensions": (
                    f"{image.get('width')} × {image.get('height')}"
                    if image.get("width") and image.get("height")
                    else "-"
                ),
                "Taille": format_bytes(image.get("size_bytes")),
            }
            for image in images
        ]
    )


def _history_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Analyse": str(item.get("analysis_id") or "-"),
                "Date": str(item.get("created_at") or "-"),
                "Modèle": (
                    f"{item.get('model_name') or '-'} · "
                    f"{item['model_version']}"
                    if item.get("model_version")
                    else str(item.get("model_name") or "-")
                ),
                "Images": int(item.get("images_count") or 0),
                "Détections": int(item.get("detections_count") or 0),
                "Confiance moyenne": item.get("mean_confidence"),
                "Classes": " · ".join(
                    f"{name} : {count}"
                    for name, count in (item.get("class_counts") or {}).items()
                )
                or "-",
            }
            for item in items
        ]
    )


def _render_record(
    record: dict[str, Any],
    *,
    uploads: list[dict[str, Any]] | None,
    key_prefix: str,
) -> None:
    images = record.get("images") or []
    class_counts = record.get("class_counts") or {}
    config = record.get("config") or {}
    model = record.get("model") or {}

    with st.container(horizontal=True):
        st.metric(
            "Images analysées",
            format_int(record.get("images_count")),
            border=True,
        )
        st.metric(
            "Détections",
            format_int(record.get("detections_count")),
            border=True,
        )
        st.metric(
            "Confiance moyenne",
            format_metric(record.get("mean_confidence")),
            border=True,
        )
        st.metric(
            "Confiance maximale",
            format_metric(record.get("max_confidence")),
            border=True,
        )

    model_text = str(model.get("name", "-"))
    if model.get("version"):
        model_text = f"{model_text} · {model['version']}"
    st.caption(
        f"Analyse {record.get('analysis_id', '-')} · "
        f"{record.get('created_at', '-')} · "
        f"Modèle {model_text} · "
        f"conf {format_metric(config.get('conf'), 2)} · "
        f"iou {format_metric(config.get('iou'), 2)} · "
        f"imgsz {config.get('imgsz', '-')} · "
        f"device {config.get('device', '-')}"
    )
    for warning in record.get("warnings") or []:
        st.warning(str(warning))

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Détections par classe")
            chart = _class_chart(class_counts)
            if chart is not None:
                st.altair_chart(chart)
            else:
                st.caption("Aucune détection pour cette analyse.")
    with right:
        with st.container(border=True):
            st.subheader("Synthèse par image")
            if images:
                st.dataframe(
                    _images_frame(images),
                    hide_index=True,
                    column_config={
                        "Confiance max": st.column_config.NumberColumn(
                            format="%.3f"
                        ),
                        "Durée (ms)": st.column_config.NumberColumn(
                            format="%.1f"
                        ),
                    },
                )
            else:
                st.caption("Aucune image dans le rapport.")

    if not record.get("detections_count"):
        st.info(
            "Aucune lésion détectée au seuil de confiance actuel. "
            "Abaissez le seuil de confiance pour explorer davantage de "
            "prédictions."
        )

    if uploads:
        st.markdown("#### Images annotées")
        columns = st.columns(2) if len(images) > 1 else st.columns(1)
        for index, image in enumerate(images):
            detections = image.get("detections") or []
            uploaded = (
                uploads[index].get("bytes")
                if index < len(uploads)
                else None
            )
            with columns[index % len(columns)]:
                with st.container(border=True):
                    if uploaded:
                        annotated = render_detections(
                            uploaded, detections, max_size=1100
                        )
                        st.image(
                            annotated or uploaded,
                            caption=str(
                                image.get("filename") or f"Image {index + 1}"
                            ),
                            width="stretch",
                        )
                    else:
                        st.caption(
                            f"Image non disponible : "
                            f"{image.get('filename', index + 1)}"
                        )
                    st.caption(
                        f"{format_int(len(detections))} détection(s) · "
                        f"confiance max "
                        f"{format_metric(image.get('max_confidence'))} · "
                        f"{format_metric(image.get('processing_ms'), 1)} ms"
                    )
                    if detections:
                        with st.expander(
                            f"Détails des détections ({len(detections)})"
                        ):
                            st.dataframe(
                                _detections_frame(detections),
                                hide_index=True,
                                column_config={
                                    "Confiance": st.column_config.NumberColumn(
                                        format="%.3f"
                                    )
                                },
                            )
    elif images:
        with st.container(border=True):
            st.subheader("Détections par image")
            for image in images:
                detections = image.get("detections") or []
                with st.expander(
                    f"{image.get('filename', 'Image')} · "
                    f"{len(detections)} détection(s)"
                ):
                    if detections:
                        st.dataframe(
                            _detections_frame(detections),
                            hide_index=True,
                            column_config={
                                "Confiance": st.column_config.NumberColumn(
                                    format="%.3f"
                                )
                            },
                        )
                    else:
                        st.caption("Aucune détection sur cette image.")

    st.download_button(
        "Télécharger le rapport JSON",
        data=json.dumps(record, indent=2, ensure_ascii=False),
        file_name=f"{record.get('analysis_id', 'analyse')}.json",
        mime="application/json",
        icon=":material/download:",
        key=f"{key_prefix}_download",
    )


try:
    model_info = _load_model_info()
except api.BackendAPIError as exc:
    st.error(f"Service de prédiction indisponible : {exc.message}")
    st.info(
        "Démarrez le backend puis réessayez : "
        "`docker compose up -d backend frontend` (ou "
        "`python backend/manage.py runserver` en local)."
    )
    if exc.code:
        st.caption(f"Code d'erreur : {exc.code}")
    st.stop()

model = model_info.get("model") or {}
inference = model_info.get("inference") or {}
limits = model_info.get("limits") or {}
classes = [str(name) for name in (model_info.get("classes") or [])]
model_available = bool(model.get("exists"))
max_files = max(1, int(limits.get("max_files") or DEFAULT_MAX_FILES))
max_size_bytes = max(
    1, int(limits.get("max_file_size_bytes") or DEFAULT_MAX_SIZE_BYTES)
)
allowed_types = [
    str(extension).lstrip(".").lower()
    for extension in (limits.get("allowed_extensions") or DEFAULT_TYPES)
]
default_conf = float(inference.get("conf", 0.25))
default_iou = float(inference.get("iou", 0.7))
default_imgsz = int(inference.get("imgsz", 640))
max_size_mb = max(1, max_size_bytes // (1024 * 1024))

with st.container(border=True):
    st.subheader("Modèle déployé")
    with st.container(horizontal=True):
        st.metric("Modèle", str(model.get("name") or "-"), border=True)
        st.metric("Classes", format_int(len(classes)), border=True)
        st.metric(
            "Taille du modèle",
            format_bytes(model.get("size_bytes")),
            border=True,
        )
        st.metric(
            "Seuil par défaut",
            format_metric(default_conf, 2),
            border=True,
        )
    model_sha = str(model.get("sha256") or "")
    model_version = str(model.get("version") or "").strip()
    model_source = (
        f"registre local ({model_version})"
        if model_version
        else "params.yaml"
    )
    model_details = [
        f"Chemin : `{model.get('path', '-')}`",
        f"Source : {model_source}",
        (
            f"Empreinte SHA-256 : `{model_sha[:16]}…`"
            if model_sha
            else "Empreinte SHA-256 : -"
        ),
        f"Classes : {', '.join(classes) if classes else 'inconnues'}",
    ]
    if model.get("modified_at"):
        model_details.append(f"Modifié le {model['modified_at']}")
    st.caption(" · ".join(model_details))
    for warning in model_info.get("warnings") or []:
        st.warning(str(warning))
    st.caption(
        f"Limites : {max_files} image(s) maximum, "
        f"{format_bytes(max_size_bytes)} par fichier, formats "
        f"{', '.join(allowed_types)}."
    )

if not model_available:
    st.error(
        "Le modèle entraîné est introuvable sur le serveur. Déployez un "
        "modèle dans `runs/vision/` ou vérifiez `params.yaml` avant de "
        "lancer une prédiction."
    )

with st.container(border=True):
    st.subheader("Téléverser des images")
    uploaded_files = st.file_uploader(
        "Images à analyser",
        type=allowed_types,
        accept_multiple_files=True,
        max_upload_size=max_size_mb,
        key="upload_files",
        help=(
            "Formats acceptés : "
            f"{', '.join(allowed_types)}. "
            f"Jusqu'à {max_files} images et {format_bytes(max_size_bytes)} "
            "par fichier."
        ),
        disabled=not model_available,
    )
    with st.expander("Paramètres d'inférence", icon=":material/tune:"):
        with st.container(horizontal=True):
            conf = st.slider(
                "Seuil de confiance",
                min_value=0.0,
                max_value=1.0,
                value=min(1.0, max(0.0, default_conf)),
                step=0.05,
                key="upload_conf",
            )
            iou = st.slider(
                "Seuil IoU",
                min_value=0.05,
                max_value=1.0,
                value=min(1.0, max(0.05, default_iou)),
                step=0.05,
                key="upload_iou",
            )
            imgsz_options = sorted(
                {320, 480, 640, 800, 960, 1280, default_imgsz}
            )
            imgsz_options = [
                value for value in imgsz_options if 32 <= value <= 4096
            ] or [640]
            imgsz = st.selectbox(
                "Taille d'inférence (px)",
                options=imgsz_options,
                index=imgsz_options.index(default_imgsz)
                if default_imgsz in imgsz_options
                else 0,
                key="upload_imgsz",
            )
    submitted = st.button(
        "Lancer l'analyse",
        type="primary",
        icon=":material/search:",
        disabled=not model_available,
        key="upload_submit",
    )

if submitted:
    files = list(uploaded_files or [])
    if not files:
        st.warning("Ajoutez au moins une image avant de lancer l'analyse.")
    elif len(files) > max_files:
        st.error(
            f"Trop d'images : {len(files)} sélectionnées pour une limite "
            f"de {max_files}."
        )
    else:
        payload: list[tuple[str, bytes, str]] = []
        validation_error: str | None = None
        for uploaded in files:
            content = uploaded.getvalue()
            if len(content) > max_size_bytes:
                validation_error = (
                    f"Le fichier {uploaded.name} dépasse la taille maximale "
                    f"de {format_bytes(max_size_bytes)}."
                )
                break
            payload.append(
                (
                    str(uploaded.name),
                    content,
                    str(uploaded.type or "application/octet-stream"),
                )
            )
        if validation_error:
            st.error(validation_error)
        else:
            try:
                with st.spinner("Analyse des images en cours…"):
                    record = api.predict_images(
                        payload,
                        conf=conf,
                        iou=iou,
                        imgsz=int(imgsz),
                    )
            except api.BackendAPIError as exc:
                st.error(f"Échec de l'analyse : {exc.message}")
                if exc.code:
                    st.caption(
                        "Code : "
                        f"{exc.code}"
                        + (
                            f" · HTTP {exc.status_code}"
                            if exc.status_code
                            else ""
                        )
                    )
            else:
                st.session_state["upload_prediction"] = {
                    "record": record,
                    "uploads": [
                        {"filename": filename, "bytes": content}
                        for filename, content, _ in payload
                    ],
                }
                st.session_state.pop("upload_history_select", None)
                _load_history.clear()
                _load_history_detail.clear()
                st.success("Analyse terminée.")

analysis = st.session_state.get("upload_prediction")
if analysis:
    st.space("small")
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button(
            "Effacer le résultat",
            icon=":material/delete:",
            on_click=_clear_result,
            key="clear_prediction",
        )
    st.subheader("Résultat de l'analyse")
    _render_record(
        analysis["record"],
        uploads=analysis.get("uploads"),
        key_prefix="current_prediction",
    )

st.space("small")
st.subheader("Historique des analyses")
history_error = False
try:
    history = _load_history(20)
except api.BackendAPIError as exc:
    st.warning(f"Historique indisponible : {exc.message}")
    history = []
    history_error = True

if history_error:
    st.caption("Impossible de charger l'historique pour le moment.")
elif not history:
    st.caption(
        "Aucune analyse enregistrée pour le moment. Les images "
        "téléversées ne sont pas conservées : seul le rapport de "
        "détections est historisé."
    )
else:
    st.dataframe(
        _history_frame(history),
        hide_index=True,
        column_config={
            "Confiance moyenne": st.column_config.NumberColumn(
                format="%.3f"
            )
        },
    )
    history_ids = [str(item["analysis_id"]) for item in history]
    selected_id = st.selectbox(
        "Consulter une analyse",
        options=history_ids,
        format_func=lambda value: next(
            (
                f"{item['created_at']} · {item['analysis_id']} · "
                f"{item.get('images_count', 0)} image(s)"
                for item in history
                if str(item["analysis_id"]) == value
            ),
            value,
        ),
        key="upload_history_select",
    )
    current_analysis_id = (
        (analysis or {}).get("record", {}).get("analysis_id")
    )
    if current_analysis_id and selected_id == current_analysis_id:
        st.caption(
            "Cette analyse correspond au résultat courant affiché ci-dessus."
        )
    else:
        try:
            with st.spinner("Chargement de l'analyse…"):
                detail = _load_history_detail(selected_id)
        except api.BackendAPIError as exc:
            st.error(f"Impossible de charger l'analyse : {exc.message}")
        else:
            with st.container(border=True):
                _render_record(
                    detail,
                    uploads=None,
                    key_prefix=f"history_{selected_id}",
                )
