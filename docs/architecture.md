# Architecture et flux de données

Ce document décrit l'architecture réelle du dépôt et les flux de données entre
les composants. Les responsabilités sont volontairement séparées : Django reste
une couche API/applicative, le ML et l'inférence YOLO vivent dans
`ml/prefect/vision/`, et l'orchestration dans `ml/prefect/flows/` et
`ml/prefect/deployments.py`.

## 1. Vue d'ensemble

```mermaid
flowchart TB
    subgraph Client["Clients"]
        User["Utilisateur / navigateur"]
        CLI["CLI locale<br/>python main.py"]
    end

    subgraph Front["Frontend Streamlit<br/>frontend/"]
        UI["app.py + app_pages/<br/>overview, dataset, experiments,<br/>new_prediction, predictions"]
        DataLayer["utils/data.py<br/>lecture seule data/, runs/, params.yaml"]
        APIClient["utils/api.py<br/>client HTTP"]
    end

    subgraph Back["Backend Django<br/>backend/"]
        Views["aerosense_api/views.py<br/>/api/models, /api/predictions,<br/>/api/metrics, /healthz"]
        Services["aerosense_api/services.py<br/>validation upload, historique JSON,<br/>registre actif, repli params"]
    end

    subgraph ML["ML et orchestration<br/>ml/prefect/"]
        Vision["vision/<br/>validation, anomalies, groupes,<br/>split, audit, dataset_builder,<br/>training, evaluation, inference,<br/>model_registry, params"]
        Flows["flows/<br/>vision_preprocessing_flow,<br/>vision_training_flow"]
        Track["mlflow_utils/<br/>tracker, task_metrics, prometheus"]
        Deploy["deployments.py"]
    end

    subgraph Infra["Services Docker"]
        DB[("PostgreSQL<br/>aerosense_db, prefect_db")]
        MLflow["MLflow<br/>tracking + artefacts"]
        Prefect["Prefect Server + Worker"]
        Prom["Prometheus"]
        Graf["Grafana"]
        Caddy["Caddy (prod)<br/>proxy unique"]
    end

    subgraph Storage["Stockage local / volumes"]
        Raw["data/raw/<br/>immuable"]
        Processed["data/processed/vision/<br/>v2 (v3 non créée)"]
        Meta["data/metadata/vision/<br/>groupes, manifeste, corrections"]
        Runs["runs/vision/<br/>runs YOLO, évaluations,<br/>prédictions, audits, tracker"]
        StorageDir["storage/<br/>model_registry, api_predictions,<br/>observability"]
    end

    User --> UI
    User --> Caddy
    Caddy --> Front
    Caddy --> Back
    UI --> DataLayer
    UI --> APIClient
    DataLayer --> Raw
    DataLayer --> Processed
    DataLayer --> Meta
    DataLayer --> Runs
    APIClient -->|HTTP| Views
    Views --> Services
    Services -->|appel Python direct| Vision
    Services --> StorageDir
    Services --> Runs
    CLI --> Vision
    CLI --> Flows
    CLI --> Track
    CLI --> Deploy
    Vision --> Raw
    Vision --> Processed
    Vision --> Meta
    Vision --> Runs
    Vision --> StorageDir
    Vision --> Track
    Track --> MLflow
    Track --> StorageDir
    Deploy --> Prefect
    Flows --> Prefect
    Prefect --> Vision
    Flows --> MLflow
    Flows --> Runs
    Back --> DB
    MLflow --> DB
    Prefect --> DB
    DB --- Storage
    Prom -->|scrape /api/metrics/prometheus/| Views
    Graf --> Prom
    Front --> MLflow
    Front --> Prefect
```

Notes de déploiement :

- **Développement** (`docker-compose.yml`) : 8 services (`db`, `mlflow`,
  `prefect-server`, `prefect-worker`, `backend`, `frontend`, `prometheus`,
  `grafana`), ports publiés, code monté, `runserver`/`DEBUG=True`.
- **Production** (`docker-compose.prod.yml`) : ajoute `proxy` (Caddy), passe le
  backend sous gunicorn + WhiteNoise (`config.settings_prod`), masque les ports
  internes, limite les ressources et redémarre les services. Caddy route
  `/healthz/*`, `/api/*`, `/admin/*`, `/static/*` vers `backend:8000` et le
  reste vers `frontend:8501`.
- **Worker Prefect** : n'embarque ni Torch/Ultralytics ni GPU ; les
  déploiements enregistrés sont en mode plan/audit (`execute: False`). Un
  entraînement réel s'exécute dans un environnement équipé.

## 2. Flux hors ligne : données → dataset → modèle → évaluation

```mermaid
flowchart LR
    Raw["data/raw/<br/>images Roboflow + capteurs"] --> Val["validate-annotations<br/>validation structurelle"]
    Raw --> Anom["detect-anomalies<br/>seuils géométriques"]
    Raw --> Group["build-grouping<br/>groupes physiques + pHash"]
    Group --> Split["build-split-manifest<br/>split par groupes + équilibrage"]
    Meta["data/metadata/vision/<br/>tables manuelles"] --> Group
    Meta --> Split
    Split --> Audit["audit-dataset<br/>contrôles + distributions"]
    Anom --> Review["review-annotations<br/>file de revue + journal"]
    Split --> Review
    Raw --> Build["build-dataset --version vN<br/>refuse toute cible existante"]
    Split --> Build
    Build --> V3["data/processed/vision/<br/>v2 immuable ; v3 après validation humaine"]
    V3 --> Train["training run --execute<br/>YOLO11n (GPU/CPU)"]
    Train --> RunDir["runs/vision/<nom>/<br/>weights, results.csv, args.yaml, plots"]
    RunDir --> Tracker["experiments log<br/>JSON local + MLflow optionnel"]
    Tracker --> ExpJson["runs/vision/experiments/<br/>provenance du run"]
    RunDir --> Eval["evaluation run --execute<br/>split gelé (test)"]
    Eval --> EvalJson["runs/vision/evaluation/<br/>métriques + hash modèle/données"]
    RunDir --> Infer["inference run --execute<br/>prédictions sur dossier/image"]
    Infer --> PredDir["runs/vision/predictions/<br/>rapport JSON + images annotées"]
```

Le pipeline est orchestré par `python main.py pipeline run` : mode Prefect
(`vision_preprocessing_flow`) ou mode local, avec plan par défaut et création
de version uniquement si `build_dataset.version` ou `build_dataset.output` est
explicitement demandé. Aucune étape n'écrase `data/raw/` ni une version
existante de dataset. Les sorties d'audit sont régénérables sous
`runs/vision/{grouping_audit,dataset_audit,annotation_review,anomaly_audit}/`.

## 3. Flux en ligne : téléversement, inférence, historique, observabilité

```mermaid
sequenceDiagram
    autonumber
    actor U as Utilisateur
    participant S as Frontend Streamlit
    participant B as Backend Django
    participant R as Registre / params
    participant I as ml/prefect/vision/inference.py
    participant H as storage/api_predictions
    participant M as storage/observability
    participant P as Prometheus / Grafana

    U->>S: Choisit 1..N images + paramètres
    S->>B: GET /api/models/ (modèle actif)
    B->>R: Résout version active ou repli params.yaml
    R-->>B: modèle + SHA-256 + warnings éventuels
    B-->>S: model.source/version, classes, seuils, limites
    U->>S: Lance l'analyse
    S->>B: POST /api/predictions/ (multipart, images en mémoire)
    B->>B: Valide nb fichiers, taille, MIME, décodage Pillow
    B->>I: predict_single_image (modèle YOLO en cache processus)
    I-->>B: détections + timings
    B->>H: Écrit le rapport JSON (jamais les images)
    B->>M: Enregistre les métriques de la requête/analyse
    B-->>S: 201 rapport complet
    S-->>U: Tableaux, graphiques, images annotées, export JSON
    B-->>P: GET /api/metrics/prometheus/ (scrape)
    S->>B: GET /api/predictions/history/
    B->>H: Lit les résumés JSON
```

Points clés :

- Les images téléversées restent en mémoire ; **aucune image n'est écrite sur
  disque** par l'API. Seul le rapport JSON (`analysis_id`, modèle, config,
  statistiques, détections par image) est persisté sous
  `PREDICTION_HISTORY_DIR` (défaut `storage/api_predictions/`).
- Le modèle est chargé dans `ml/prefect/vision/inference.py` (cache processus
  indexé par chemin + mtime + taille) ; le backend ne fait que déléguer.
- Le modèle actif est résolu depuis le registre local
  (`storage/model_registry/registry.json` et `versions/vN/model.pt`). Si le
  registre est absent, illisible ou si les poids gérés sont altérés, le
  backend retombe sur `inference.model` de `params.yaml`, expose
  `model.source = "params"` et ajoute un avertissement dans `warnings`.
- Le frontend lit les artefacts hors ligne en lecture seule ; il interroge
  l'API pour la page **Nouvelle prédiction** et l'historique.
- Prometheus scrape `GET /api/metrics/prometheus/` du backend (15 s) ;
  Grafana provisionne la source `AeroSense Prometheus` (uid
  `aerosense-prometheus`) et le tableau de bord `AeroSense ML — Observabilité`
  (15 panneaux, dossier `AeroSense`).

## 4. Registre local et promotion de modèle

```mermaid
flowchart LR
    W["Poids .pt entraînés<br/>runs/vision/<run>/weights/best.pt"] --> DeployCmd["python main.py models deploy<br/>--name --notes [--registry-dir]"]
    DeployCmd --> Check["Vérifie .pt, classes, dataset<br/>SHA-256, déduplication"]
    Check --> Version["versions/vN/model.pt<br/>immuable"]
    Check --> Registry["registry.json atomique<br/>active_version + historique"]
    Version --> API["GET /api/models/ et inférence API"]
    Registry --> API
    Registry --> Rollback["python main.py models rollback<br/>réactive une version antérieure"]
    Rollback --> Registry
```

- Les versions ne sont jamais supprimées ; un déploiement identique
  (même SHA-256) est dédupliqué/réutilisé.
- `--dry-run` affiche l'action sans écrire. `--registry-dir` permet un registre
  isolé pour une démonstration ou un test.
- Limites : pas de MLflow Model Registry ni de verrou inter-processus ; le
  registre est local au système de fichiers.

## 5. Stockage et artefacts

| Chemin | Contenu | Règle |
| --- | --- | --- |
| `data/raw/` | Données sources (vision, capteurs) | Lecture seule, jamais modifié |
| `data/processed/vision/aircraft_damage_detection_v2/` | Dataset YOLO `v2` | Version historique immuable |
| `data/metadata/vision/` | Tables de groupes, décisions, manifeste, corrections | Versionné ; corrections humaines seulement |
| `runs/vision/` | Runs YOLO, évaluations, prédictions, audits, tracker d'expériences | Artefacts reproductibles, non suivis par Git |
| `storage/model_registry/` | Registre local des versions de modèle | Ignoré par Git, à préserver |
| `storage/api_predictions/` | Historique JSON des analyses API | Ignoré par Git, jamais d'images |
| `storage/observability/` | Métriques locales JSONL (`task_runs.jsonl`) | Append-only, tolérant aux lignes corrompues |
| `params.yaml` | Paramètres par défaut validés strictement | Ne pas modifier sans vérifier `params check` |

## 6. Composants et responsabilités

| Composant | Fichiers principaux | Rôle |
| --- | --- | --- |
| CLI unifiée | `main.py` | Registre de scripts, tests, commandes pipeline, training/evaluation/inference, modèles, métriques, déploiements ; validation `params.yaml` |
| Configuration | `params.yaml`, `ml/prefect/vision/params.py` | Défauts, chemins relatifs, surcharges CLI, rejet des clés inconnues |
| Qualité des données | `annotation_validator.py`, `anomaly_detector.py`, `grouping.py`, `split_builder.py`, `dataset_audit.py`, `annotation_review.py`, `dataset_builder.py` | Validation, groupes sans fuite, audit, revue et construction versionnée |
| Modélisation vision | `training.py`, `train_yolo.py`, `evaluation.py`, `inference.py` | Entraînement YOLO paramétré, évaluation sur split gelé, inférence image/dossier |
| Orchestration | `ml/prefect/flows/`, `ml/prefect/deployments.py` | Flux préprocessing et training (plan par défaut), enregistrement idempotent des déploiements |
| Suivi et observabilité | `ml/prefect/mlflow_utils/` | Tracker JSON local + MLflow optionnel, métriques de tâches JSONL, export Prometheus |
| API | `backend/aerosense_api/`, `backend/config/` | Endpoints JSON, validation d'upload, historique, résolution du modèle actif |
| Interface | `frontend/` | 5 pages Streamlit (`st.navigation`/`st.Page`), lecture seule des artefacts, analyse via API |
| Monitoring | `monitoring/` | Configuration Prometheus et tableau de bord/datasource Grafana |
| Déploiement | `docker-compose.yml`, `docker-compose.prod.yml`, `deploy/caddy/Caddyfile`, Dockerfiles | Stack dev 8 services et surcouche prod avec proxy Caddy |
