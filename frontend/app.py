"""Point d'entrée du frontend Streamlit AeroSense ML."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

st.set_page_config(
    page_title="AeroSense ML",
    page_icon=":material/flight_takeoff:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_LOGO = APP_DIR / "assets" / "logo.svg"
if _LOGO.is_file():
    st.logo(str(_LOGO), size="large")

PAGE_SUBTITLES = {
    "Vue d'ensemble": (
        "Inspection visuelle assistée par IA — suivi du dataset, des modèles "
        "et des services AeroSense."
    ),
    "Jeu de données": (
        "Explorer les images annotées, la répartition des splits et les "
        "contrôles qualité du dataset gelé."
    ),
    "Expériences": (
        "Comparer les entraînements YOLO, analyser les courbes et consulter "
        "les évaluations sur split de test."
    ),
    "Nouvelle prédiction": (
        "Téléverser des images et visualiser les lésions détectées avec "
        "leurs classes, scores de confiance et boîtes englobantes."
    ),
    "Rapports d'inférence": (
        "Parcourir les rapports d'inférence produits sur le dataset et "
        "contrôler les confiances par classe."
    ),
}

navigation = st.navigation(
    [
        st.Page(
            APP_DIR / "app_pages" / "overview.py",
            title="Vue d'ensemble",
            icon=":material/dashboard:",
            default=True,
        ),
        st.Page(
            APP_DIR / "app_pages" / "dataset.py",
            title="Jeu de données",
            icon=":material/database:",
        ),
        st.Page(
            APP_DIR / "app_pages" / "experiments.py",
            title="Expériences",
            icon=":material/query_stats:",
        ),
        st.Page(
            APP_DIR / "app_pages" / "new_prediction.py",
            title="Nouvelle prédiction",
            icon=":material/upload_file:",
        ),
        st.Page(
            APP_DIR / "app_pages" / "predictions.py",
            title="Rapports d'inférence",
            icon=":material/photo_library:",
        ),
    ],
    position="top",
)

st.title(navigation.title)
_subtitle = PAGE_SUBTITLES.get(str(navigation.title))
if _subtitle:
    st.caption(_subtitle)

navigation.run()
