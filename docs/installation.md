# Installation et lancement

Ce document couvre trois modes : installation locale Windows (pour le pipeline
ML et les tests), stack Docker de développement (8 services) et surcouche de
production (gunicorn/WhiteNoise/Caddy). Il commence par la procédure à suivre
après un `git pull` ou un clone, puis détaille chaque mode. Le détail de la
configuration de production et ses limites se trouvent aussi dans le `ReadME`
(section « Déploiement production »).

## 0. Après un pull : rendre le projet complet opérationnel

### 0.1 Ce que Git fournit et ce qu'il faut fournir en plus

| Élément | Versionné dans Git ? | Remarque |
| --- | --- | --- |
| Code, tests, docs, `params.yaml`, `docker-compose*.yml`, `.env.example`, `.env.prod.example` | Oui | Base du dépôt |
| `runs/vision/` (poids `best.pt`, rapports, journaux) | Oui | Permet `/api/models/` et les commandes vision sans entraînement préalable |
| `aerosence_workspace/` (rapports d'audit vision) | Oui | Utilisé notamment par la configuration par défaut |
| `data/` (≈ 16,5 Go, 19 311 fichiers) | **Non** (ignoré par `.gitignore`, déclaré dans `data.dvc`) | **Obligatoire** pour le dataset, les pages frontend « Jeu de données »/« Expériences » et tout le volet capteurs |
| `storage/` | **Non** | Créé au premier lancement ; contient l'historique API, le registre local et les métriques |
| `runs/sensors/` | **Non** (ignoré) | Rapports capteurs locaux à produire ou copier |
| `.env`, `.env.prod` | **Non** | À créer depuis les fichiers `.example` |
| `venv/` | **Non** | À créer localement |

**Point d'attention sur `data/`** : un simple `git pull` ne restaure pas les
données. Le fichier `data.dvc` les décrit et `.dvc/config` pointe vers un remote
DVC local (`../storage`) qui n'est pas versionné dans Git. Après un pull, il
faut donc soit :

1. récupérer le dossier `data/` complet auprès de l'équipe qui héberge les
   données et le placer à la racine du dépôt (en respectant l'arborescence
   attendue par `params.yaml` : `data/processed/vision/aircraft_damage_detection_v2/`,
   `data/metadata/vision/`, `data/raw/sensors/...`, `data/processed/sensors/`) ;
2. soit configurer un remote DVC accessible (ou fournir `storage/`), installer
   DVC (`python -m pip install dvc`) puis lancer `dvc pull` depuis la racine.

Arborescence minimale attendue pour que tout fonctionne :

```text
data/
  processed/vision/aircraft_damage_detection_v2/   # images + labels + data.yaml
  metadata/vision/                                  # manifestes et groupes physiques
  raw/sensors/...                                   # AE Features, AE Signals, SHM_XB2.mat
  processed/sensors/ae_features/                    # cache AE (sinon `sensors prepare`)
```

`runs/` est suivi pour la vision (les nouveaux fichiers restent ignorés par
`.gitignore`), mais `runs/sensors/` ne l'est pas : les rapports capteurs de
référence décrits dans [`capteurs_donnees.md`](capteurs_donnees.md) doivent être
régénérés localement ou copiés.

### 0.2 Parcours recommandé : tout lancer avec Docker

Prérequis : Docker Desktop (ou Docker Engine + Compose v2) démarré, ports
`8000`, `5000`, `4200`, `8501`, `9090`, `3000` et `5432` disponibles, et le
dossier `data/` en place (section 0.1).

```powershell
# Depuis la racine du dépôt
Copy-Item .env.example .env
New-Item -ItemType Directory -Force storage | Out-Null
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

Résultat attendu : les 8 services démarrent ; `db`, `mlflow`,
`prefect-server`, `backend`, `frontend`, `prometheus` et `grafana` sont
`healthy`, `prefect-worker` est `Up` (il enregistre les 2 déploiements Prefect).

Vérifications rapides :

```powershell
curl.exe -s http://localhost:8000/healthz/
curl.exe -s http://localhost:8000/api/models/
curl.exe -s http://localhost:5000/health
curl.exe -s http://localhost:4200/api/health
```

Interfaces à ouvrir :

- frontend Streamlit : http://localhost:8501 (5 pages) ;
- backend Django : http://localhost:8000 ;
- MLflow : http://localhost:5000 ;
- Prefect : http://localhost:4200 ;
- Prometheus : http://localhost:9090 ;
- Grafana : http://localhost:3000 (identifiants dans `.env`, valeurs
  d'exemple `aerosense_user_super` / `aerosense_pass_super` à changer).

Pour arrêter sans perdre les volumes : `docker compose down` (ne jamais ajouter
`-v` sans besoin explicite). En cas de problème :
`docker compose logs -f backend frontend prefect-worker`.

### 0.3 Parcours local Windows (tests, pipeline Python, backend/frontend sans Docker)

```powershell
# Depuis la racine du dépôt
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
# Dépendances non incluses dans requirements.txt mais nécessaires au frontend,
# aux tests et au volet capteurs (h5py pour la sonde des fichiers MAT v7.3) :
python -m pip install streamlit requests pandas scipy h5py
# Optionnel, uniquement pour journaliser vers MLflow depuis la machine hôte :
# python -m pip install mlflow==2.17.0

python main.py params check
python main.py tests run-all
```

- `--extra-index-url https://download.pytorch.org/whl/cu124` est nécessaire
  car `requirements.txt` épingle `torch==2.6.0+cu124`, absent de l'index PyPI
  par défaut ; sans GPU NVIDIA, PyTorch fonctionne en mode CPU (`--device cpu`
  pour les commandes qui l'acceptent, `PREDICTION_DEVICE=cpu` pour le backend) ;
- `params check` affiche le SHA-256 de `params.yaml` (le fichier courant est
  celui du dépôt ; ne pas le modifier sans mettre à jour
  [`scenario_demo.md`](scenario_demo.md)) ;
- `tests run-all` exécute la suite complète (170 tests observés le 29/12/2026,
  tous réussis) ; la suite crée ses propres datasets temporaires et n'écrit ni
  dans `data/processed/` ni dans `runs/` ;
- si PowerShell refuse l'activation du venv :
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` pour la session
  courante uniquement.

Backend et frontend locaux (sans Docker), dans deux terminaux avec le venv
activé :

```powershell
# Terminal 1 — backend Django (SQLite par défaut)
Set-Location backend
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
Set-Location ..

# Terminal 2 — frontend Streamlit
$env:BACKEND_API_URL = "http://localhost:8000"
streamlit run frontend/app.py
```

Ne pas exporter `DB_HOST=db` depuis `.env.example` dans le terminal local :
`.env` n'est lu que par Docker Compose, et `DB_HOST=db` ferait pointer Django
vers le conteneur PostgreSQL. Sans `DB_HOST`, Django utilise
`backend/db.sqlite3` après `migrate`.

### 0.4 Commandes du volet capteurs (données AE et SHM en place)

À exécuter depuis la racine avec le venv activé. Le détail du protocole et des
résultats est dans [`capteurs_donnees.md`](capteurs_donnees.md).

```powershell
python main.py sensors explore

# Uniquement si le cache data/processed/sensors/ae_features est absent
# (nécessite MATLAB dans le PATH pour convertir les tables Features_*.mat) :
python main.py sensors prepare --dry-run
python main.py sensors prepare

# Baseline temporelle AE (sans écraser les rapports de référence) :
python main.py sensors baseline plan
python main.py sensors baseline run --execute --no-mlflow --name ae_phase_logreg_local

# Modèles séquentiels CNN 1D / GRU (CPU par défaut ; --device auto si GPU CUDA) :
python main.py sensors sequence plan
python main.py sensors sequence run --execute --no-mlflow --architecture cnn1d --name ae_phase_cnn1d_local
python main.py sensors sequence run --execute --no-mlflow --architecture gru --name ae_phase_gru_local
```

- `sensors explore` nécessite `h5py` pour sonder les 3 fichiers `Signals_*.mat`
  v7.3 (les 7 fichiers v5 utilisent uniquement la bibliothèque standard) ;
- `sensors prepare` lit les `Features_*.mat` (pas les `Signals_*.mat` géants)
  et écrit le cache dans `data/processed/sensors/ae_features/` ; sans MATLAB,
  copier ce cache depuis une machine où il existe déjà ;
- pour journaliser dans MLflow depuis l'hôte, installer `mlflow==2.17.0` et
  ajouter `--mlflow-uri http://localhost:5000 --mlflow-experiment aerosense-sensors`
  (ou lancer la baseline sklearn dans le worker Docker, qui contient MLflow) :

```powershell
docker compose exec -T prefect-worker sh -lc "cd /app && python main.py sensors baseline run --execute --name ae_phase_logreg_mlflow --output runs/sensors/baseline/ae_phase_logreg_mlflow.json --overwrite"
```

Le worker Docker ne contient ni `torch` ni `h5py` : les modèles séquentiels
CNN/GRU doivent être entraînés sur l'hôte (ou dans une image adaptée), pas via
le worker.

## 1. Prérequis

| Outil | Version observée dans le dépôt | Remarque |
| --- | --- | --- |
| Windows | Windows 11, PowerShell 7 | Environnement de développement documenté |
| Python local | 3.13.15 | Images Docker : `python:3.11-slim` |
| Git | — | Nécessaire pour le clone et l'historique |
| Docker + Compose v2 | Docker 29.9.2 | Requis pour les modes conteneurisés |
| GPU NVIDIA (optionnel) | RTX 2070 Max-Q, 8 Go de VRAM | Utilisé localement (`device: "0"`) ; l'inférence conteneurisée du backend est en CPU |
| MATLAB (optionnel) | Version locale avec `export_ae_features.m` | Requis seulement pour régénérer le cache AE (`sensors prepare`) |
| h5py (local) | 3.16.0 | Requis pour la sonde des fichiers `Signals_*.mat` v7.3 ; non inclus dans `requirements.txt` |

Les dépendances Python principales sont dans `requirements.txt` : Django,
Pillow, NumPy, OpenCV, Ultralytics, PyTorch, Prefect, scikit-learn,
scikit-image, ImageHash. Ne sont **pas** incluses dans `requirements.txt` et
doivent être ajoutées pour un usage local complet : `streamlit`, `requests`,
`pandas`, `scipy`, `h5py` ; `mlflow==2.17.0` reste optionnel (client de suivi
depuis l'hôte). Les images Docker installent leurs propres dépendances
(backend : Django, Psycopg, Torch CPU, Ultralytics ; worker : Prefect, MLflow,
pandas, scikit-learn ; frontend : Streamlit, requests, pandas, NumPy, PyYAML).

## 2. Installation locale Windows

### 2.1 Environnement Python

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
# Pour l'interface Streamlit locale, les tests et les capteurs :
python -m pip install streamlit requests pandas scipy h5py
```

L'option `--extra-index-url` de la commande précédente est indispensable pour
résoudre `torch==2.6.0+cu124` (voir section 0.3).

Vérifications :

```powershell
python --version
python -c "import torch, ultralytics, django, yaml, streamlit, scipy, h5py; print(torch.__version__, torch.cuda.is_available())"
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
  (ou le repli `params.yaml`) ; les poids de référence sont présents dans
  `runs/vision/` après le pull.

Variables utiles du backend : `AEROSENSE_ROOT` (racine du dépôt par défaut),
`PREDICTION_DEVICE` (`cpu` par défaut, `0` pour un GPU CUDA),
`PREDICTION_HISTORY_DIR`, `MODEL_REGISTRY_DIR`, `TASK_METRICS_DIR`,
`PREDICTION_MAX_FILES`, `PREDICTION_MAX_FILE_SIZE`. Les seuils d'inférence par
défaut viennent de `params.yaml` (`inference`).

### 2.3 Lancer le frontend Streamlit en local

Dans un second terminal, avec le backend démarré :

```powershell
.\venv\Scripts\Activate.ps1
$env:BACKEND_API_URL = "http://localhost:8000"
streamlit run frontend/app.py
```

Le frontend lit en lecture seule `data/`, `runs/vision/` et `params.yaml` via
`AEROSENSE_ROOT` (racine du dépôt par défaut). Sans le dossier `data/`, les
pages « Jeu de données » et « Expériences » n'ont pas de données à afficher.
Seule la page **Nouvelle prédiction** écrit indirectement : elle appelle l'API,
et le backend seul persiste l'historique JSON sous `storage/api_predictions/`
(aucune image téléversée n'est conservée).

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
New-Item -ItemType Directory -Force storage | Out-Null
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

Les montages Docker attendent `./data`, `./runs`, `./params.yaml`,
`./main.py`, `./ml`, `./backend`, `./frontend`, `./storage` et
`./aerosence_workspace`. Si `data/` est absent au premier démarrage, Docker crée
un dossier vide et la stack démarre quand même, mais les pages qui lisent les
données et les commandes capteurs échouent : placer `data/` (section 0.1) avant
le démarrage recommandé.

Commandes courantes :

```powershell
docker compose logs -f backend frontend
docker compose ps
docker compose down          # conserve les volumes ; ne pas utiliser -v sans besoin explicite
```

Le worker Prefect ne dispose pas d'Ultralytics/Torch/GPU ni de `h5py` : les
déploiements sont en mode plan/audit par défaut, la baseline sklearn AE
fonctionne dans le worker, et la sonde des `Signals_*.mat` v7.3 y signale une
erreur `h5py` sans bloquer l'exploration. Un entraînement réel YOLO ou un
modèle séquentiel CNN/GRU doit être lancé dans un environnement équipé
(`python main.py training run --execute` ou
`python main.py sensors sequence run --execute --architecture cnn1d` sur la
machine avec GPU) ou après adaptation volontaire de l'image worker.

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
New-Item -ItemType Directory -Force storage | Out-Null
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
| Docker dev | `docker compose ps` (services `healthy`), `curl.exe -s http://localhost:8000/healthz/`, `curl.exe -s http://localhost:8000/api/models/`, `curl.exe -s http://localhost:5000/health`, `curl.exe -s http://localhost:4200/api/health` |
| Frontend | ouvrir http://localhost:8501 (ou http://localhost:8080 en prod locale via Caddy) : les 5 pages se chargent sans exception |
| Données | `data/processed/vision/aircraft_damage_detection_v2/data.yaml` existe ; `python main.py sensors explore` s'exécute (10/10 tables `Signals` sondées si `h5py` est installé) |
| Observabilité | http://localhost:9090 (cible `aerosense-backend` `up`), http://localhost:3000 (`AeroSense ML — Observabilité`) |
| Prod | `curl.exe -s http://localhost:8080/healthz/`, `curl.exe -s http://localhost:8080/api/models/` |

## 6. Dépannage

| Symptôme | Cause probable | Action |
| --- | --- | --- |
| `python main.py` refuse `params.yaml` | Clé manquante/inconnue, type invalide, ou version `v1`/`v2` interdite | Lancer `python main.py params check` et corriger le fichier ; ne pas modifier les données |
| Pages « Jeu de données »/« Expériences » vides ou erreurs de fichiers absents après un pull | `data/` n'est pas versionné dans Git | Copier `data/` ou reconfigurer le remote DVC puis `dvc pull` (section 0.1) |
| `ModuleNotFoundError: streamlit`, `pandas`, `scipy`, `h5py` ou `requests` | Dépendances optionnelles absentes de `requirements.txt` | `python -m pip install streamlit requests pandas scipy h5py` dans le venv |
| `sensors explore` signale une erreur `h5py` sur les fichiers v7.3 | `h5py` absent ou non installé dans le conteneur worker | Installer `h5py` côté hôte (`pip install h5py`) ; l'erreur est consignée par fichier sans interrompre l'exploration |
| `sensors baseline run` ou `sensors sequence run` échoue faute de cache | `data/processed/sensors/ae_features/` absent | Copier le cache ou lancer `python main.py sensors prepare` avec MATLAB dans le PATH |
| `sensors prepare` échoue | MATLAB absent ou `export_ae_features.m` introuvable | Installer MATLAB ou copier `data/processed/sensors/ae_features/` depuis une machine où le cache existe |
| Frontend affiche « Impossible de joindre l'API backend » | Backend arrêté ou mauvaise URL | Vérifier `BACKEND_API_URL` et `http://localhost:8000/healthz/` |
| `/api/models/` en `503` | Poids du modèle absents | Vérifier `runs/vision/yolo11n_baseline-2/weights/best.pt` ou le registre local |
| Backend local tente PostgreSQL et échoue | Variable `DB_HOST` exportée (ex. depuis `.env.example`) | Retirer `DB_HOST` du terminal local ; `.env` n'est destiné qu'à Docker Compose |
| `docker compose up` échoue au démarrage | Port hôte déjà utilisé ou healthcheck en échec | `docker compose ps` / `docker compose logs <service>` ; ajuster les ports dans `.env` |
| Conflit Docker prod/dev | Les deux stacks utilisent des noms/volumes distincts mais les ports hôte peuvent se chevaucher | Utiliser un projet `-p` et des ports dédiés dans un `.env.prod` de test |
| Prefect worker ne lance pas d'entraînement YOLO ou de modèle séquentiel | Image worker sans Torch/Ultralytics/GPU (et sans h5py) | Utiliser `training run --execute` ou `sensors sequence run --execute` localement sur la machine équipée, ou adapter l'image worker |
| `.env` / `.env.prod` modifiés par erreur dans Git | Ces fichiers sont ignorés par Git | Vérifier `git status` ; ne jamais forcer l'ajout de secrets |
