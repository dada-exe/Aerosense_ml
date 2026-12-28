# Installation et lancement

Ce document couvre trois modes : installation locale Windows (pour le pipeline
ML et les tests), stack Docker de développement (8 services) et surcouche de
production (gunicorn/WhiteNoise/Caddy). Le détail de la configuration de
production et ses limites se trouvent aussi dans le `ReadME`
(section « Déploiement production »).

## 1. Prérequis

| Outil | Version observée dans le dépôt | Remarque |
| --- | --- | --- |
| Windows | Windows 11, PowerShell 7 | Environnement de développement documenté |
| Python local | 3.13.15 | Images Docker : `python:3.11-slim` |
| Git | — | Nécessaire pour le clone et l'historique |
| Docker + Compose v2 | Docker 29.9.2 | Requis pour les modes conteneurisés |
| GPU NVIDIA (optionnel) | RTX 2070 Max-Q, 8 Go de VRAM | Utilisé localement (`device: "0"`) ; l'inférence conteneurisée du backend est en CPU |

Les dépendances Python principales sont dans `requirements.txt` : Django,
PyYAML, Pillow, NumPy, OpenCV, Ultralytics, PyTorch, Prefect, MLflow non inclus
(le suivi MLflow est optionnel), scikit-learn, scikit-image, ImageHash.

## 2. Installation locale Windows

### 2.1 Environnement Python

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Pour l'interface Streamlit locale et le client HTTP :
python -m pip install streamlit requests pandas
```

Vérifications :

```powershell
python --version
python -c "import torch, ultralytics, django, yaml; print(torch.__version__, torch.cuda.is_available())"
python main.py params check
python main.py tests run-all
```

`params check` affiche un SHA-256 de `params.yaml` ; il doit correspondre au
fichier courant. La suite de tests crée ses propres datasets temporaires et
n'écrit ni dans `data/processed/`, ni dans `runs/`.

### 2.2 Lancer le backend Django en local

Sans variable `DB_HOST`, Django utilise SQLite (`backend/db.sqlite3`). Ne pas
exporter `DB_HOST=db` depuis `.env.example` sur la machine hôte sans serveur
PostgreSQL accessible.

```powershell
Set-Location backend
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
Set-Location ..
```

Points de contrôle :

- `http://127.0.0.1:8000/healthz/` retourne `{"status": "ok", ...}` ;
- `http://127.0.0.1:8000/api/models/` décrit le modèle actif du registre local
  (ou le repli `params.yaml`).

Variables utiles du backend : `AEROSENSE_ROOT` (racine du dépôt par défaut),
`PREDICTION_DEVICE` (`cpu` par défaut, `0` pour un GPU CUDA),
`PREDICTION_HISTORY_DIR`, `MODEL_REGISTRY_DIR`, `TASK_METRICS_DIR`,
`PREDICTION_MAX_FILES`, `PREDICTION_MAX_FILE_SIZE`. Les seuils d'inférence par
défaut viennent de `params.yaml` (`inference`).

### 2.3 Lancer le frontend Streamlit en local

Dans un second terminal, avec le backend démarré :

```powershell
$env:BACKEND_API_URL = "http://localhost:8000"
streamlit run frontend/app.py
```

Le frontend lit en lecture seule `data/`, `runs/vision/` et `params.yaml` via
`AEROSENSE_ROOT` (racine du dépôt par défaut). Seule la page **Nouvelle
prédiction** écrit indirectement : elle appelle l'API, et le backend seul
persiste l'historique JSON sous `storage/api_predictions/` (aucune image
téléversée n'est conservée).

### 2.4 Utiliser le lanceur unique `main.py`

```powershell
python main.py --help
python main.py scripts list
python main.py tests list
python main.py params show
python main.py pipeline run --dry-run
python main.py models list
python main.py models current
python main.py metrics show
```

Les commandes d'entraînement, d'évaluation et d'inférence YOLO sont en mode
plan par défaut ; l'exécution réelle exige `--execute`. Les sorties réelles
sont versionnées sous `runs/vision/` (voir `docs/architecture.md`).

## 3. Docker — développement

La stack `docker-compose.yml` contient 8 services : `db` (PostgreSQL 16),
`mlflow`, `prefect-server`, `prefect-worker`, `backend`, `frontend`,
`prometheus`, `grafana`. Elle utilise `runserver`/`DEBUG=True`, publie les
ports sur l'hôte et monte le code.

```powershell
Copy-Item .env.example .env
# Adapter les mots de passe/ports dans .env si nécessaire (ne jamais committer .env)
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

| Service | URL / port hôte par défaut | Rôle |
| --- | --- | --- |
| `frontend` | http://localhost:8501 | Interface Streamlit (5 pages) |
| `backend` | http://localhost:8000 | API Django (`/healthz/`, `/api/`) |
| `mlflow` | http://localhost:5000 | Suivi d'expériences (serveur + artefacts) |
| `prefect-server` | http://localhost:4200 | Orchestration, UI Prefect |
| `prometheus` | http://localhost:9090 | Collecte `/api/metrics/prometheus/` |
| `grafana` | http://localhost:3000 | Tableau de bord « AeroSense ML — Observabilité » |
| `db` | localhost:5432 | PostgreSQL (`aerosense_db`, `prefect_db`) |
| `prefect-worker` | pas de port publié | Enregistre les 2 déploiements (plans/audit) |

Ordre de démarrage garanti par les healthchecks : `db` → `mlflow` et
`prefect-server` → `backend` → `prometheus` → `grafana`, et
`prefect-worker`/`frontend` après leurs prérequis sains. Le worker enregistre
les déploiements `aerosense-vision-training/vision-training-plan` et
`aerosense-vision-preprocessing/vision-preprocessing-audit` via
`python main.py deployments register --work-pool default-agent-pool`.

Commandes courantes :

```powershell
docker compose logs -f backend frontend
docker compose ps
docker compose down          # conserve les volumes ; ne pas utiliser -v sans besoin explicite
```

Le worker Prefect ne dispose pas d'Ultralytics/Torch/GPU : les déploiements
sont en mode plan/audit par défaut. Un entraînement réel doit être lancé dans
un environnement équipé (`python main.py training run --execute` sur la machine
avec GPU) ou après adaptation volontaire de l'image worker.

## 4. Docker — production

La production est une surcouche explicite : `docker-compose.prod.yml`,
`deploy/caddy/Caddyfile`, `backend/config/settings_prod.py`, `.env.prod.example`.
Seul le proxy Caddy publie des ports (HTTP `PROXY_PORT=8080`, HTTPS
`PROXY_HTTPS_PORT=8443` par défaut) ; `db`, `backend`, `frontend` et
`prometheus` ne publient plus de port, `mlflow`, `prefect-server` et `grafana`
sont limités à `127.0.0.1`.

```powershell
Copy-Item .env.prod.example .env.prod
python -c "import secrets; print(secrets.token_urlsafe(64))"
# Reporter la valeur dans SECRET_KEY et remplacer tous les CHANGE_ME dans .env.prod
# (PostgreSQL, Grafana ; adapter ALLOWED_HOSTS / CSRF_TRUSTED_ORIGINS / SITE_ADDRESS)
docker compose --env-file .env.prod -f docker-compose.yml -f docker-compose.prod.yml config --quiet
docker compose --env-file .env.prod -f docker-compose.yml -f docker-compose.prod.yml up -d --build --wait
```

- `settings_prod.py` impose `DEBUG=False`, refuse un `SECRET_KEY` absent, court
  ou de démonstration, refuse `ALLOWED_HOSTS='*'`, active les en-têtes/cookies
  sécurisés et WhiteNoise pour les statiques.
- `init-prefect-db.sql` crée `prefect_db` avec l'utilisateur `POSTGRES_USER`
  configuré.
- Vérifié lors de l'implémentation sur une stack isolée : 9 services
  (8 `healthy` + worker `Up`), routes via Caddy (`/healthz/`, `/api/`,
  `/admin/`, `/static/`, frontend) et en-têtes de sécurité. La TLS réelle avec
  un domaine public n'a pas été testée en conditions réelles : pour un
  déploiement public, définir `SITE_ADDRESS=<domaine>`, `ALLOWED_HOSTS`,
  `CSRF_TRUSTED_ORIGINS`, `SECURE_SSL_REDIRECT=True` et les ports 80/443.
- Retour arrière : conserver les volumes (`postgres_data`, `mlflow_artifacts`,
  `prefect_data`, `prometheus_data`, `grafana_data`, `caddy_data`,
  `caddy_config`) et `storage/`, puis redéployer l'image/tag précédent. Aucune
  suppression automatique de volume n'est prévue.

## 5. Vérifications après installation

| Mode | Vérification |
| --- | --- |
| Local | `python main.py params check` puis `python main.py tests run-all` |
| Docker dev | `docker compose ps` (services `healthy`), `curl.exe -s http://localhost:8000/healthz/`, `curl.exe -s http://localhost:8000/api/models/` |
| Frontend | ouvrir http://localhost:8501 (ou http://localhost:8080 en prod locale via Caddy) : les 5 pages se chargent sans exception |
| Observabilité | http://localhost:9090 (cible `aerosense-backend` `up`), http://localhost:3000 (`AeroSense ML — Observabilité`) |
| Prod | `curl.exe -s http://localhost:8080/healthz/`, `curl.exe -s http://localhost:8080/api/models/` |

## 6. Dépannage

| Symptôme | Cause probable | Action |
| --- | --- | --- |
| `python main.py` refuse `params.yaml` | Clé manquante/inconnue, type invalide, ou version `v1`/`v2` interdite | Lancer `python main.py params check` et corriger le fichier ; ne pas modifier les données |
| Frontend affiche « Impossible de joindre l'API backend » | Backend arrêté ou mauvaise URL | Vérifier `BACKEND_API_URL` et `http://localhost:8000/healthz/` |
| `/api/models/` en `503` | Poids du modèle absents | Vérifier `runs/vision/yolo11n_baseline-2/weights/best.pt` ou le registre local |
| `docker compose up` échoue au démarrage | Port hôte déjà utilisé ou healthcheck en échec | `docker compose ps` / `docker compose logs <service>` ; ajuster les ports dans `.env` |
| Conflit Docker prod/dev | Les deux stacks utilisent des noms/volumes distincts mais les ports hôte peuvent se chevaucher | Utiliser un projet `-p` et des ports dédiés dans un `.env.prod` de test |
| Prefect worker ne lance pas d'entraînement réel | Image worker sans Torch/Ultralytics/GPU | Utiliser `training run --execute` localement sur la machine GPU, ou adapter l'image worker |
| `.env` / `.env.prod` modifiés par erreur dans Git | Ces fichiers sont ignorés par Git | Vérifier `git status` ; ne jamais forcer l'ajout de secrets |
