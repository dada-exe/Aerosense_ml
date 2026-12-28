from django.urls import path

from . import views

urlpatterns = [
    path("models/", views.models_view, name="api-models"),
    path("metrics/", views.metrics_view, name="api-metrics"),
    path(
        "metrics/prometheus/",
        views.prometheus_metrics_view,
        name="api-metrics-prometheus",
    ),
    path("predictions/", views.predictions_view, name="api-predictions"),
    path(
        "predictions/history/",
        views.history_list_view,
        name="api-predictions-history",
    ),
    path(
        "predictions/history/<str:analysis_id>/",
        views.history_detail_view,
        name="api-prediction-history-detail",
    ),
]
