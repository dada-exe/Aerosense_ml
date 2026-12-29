# Scénario de démonstration

Ce scénario présenté en 10 à 15 minutes montre la chaîne complète : données
préparées et auditées, expérience YOLO suivie, modèle déployé dans le registre
local, prédiction par téléversement via l'API, historique et observabilité.
Il n'écrase ni `data/`, ni `runs/`, ni `params.yaml`.

## 1. Prérequis et vérifications avant démonstration

Depuis la racine du dépôt, avec l'environnement local installé (voir
`installation.md`) :

```powershell
python main.py params check
python main.py models list
Test-Path runs/vision/evaluation/yolo11n_baseline-2.json
```

Attendu :

- `params check` : paramètres valides, SHA-256
  `595bc421918c423fc6b5bd18bca9960c71234970b6010fedfec006fcb48e1763` pour le
  `params.yaml` courant.
- `models list` : registre local `storage/model_registry/` avec la version
  active `v1` (`baseline-2`, SHA-256 `788a9b6e...`) et `v2` (`baseline-1`).
  Sur un clone neuf sans dossier `storage/`, le registre est absent : c'est le
  comportement de repli attendu (`/api/models/` utilise `params.yaml` et
  ajoute un avertissement).
- L'évaluation de test du modèle `yolo11n_baseline-2` existe.

## 2. Démarrer les services

### Option A — Docker de développement (recommandée)

```powershell
docker compose up -d --build --wait
docker compose ps
```

Attendu : 8 services démarrés, `db`, `mlflow`, `prefect-server`, `backend`,
`frontend`, `prometheus` et `grafana` en état `healthy`, `prefect-worker` `Up`.
URLs : frontend http://localhost:8501, backend http://localhost:8000, MLflow
http://localhost:5000, Prefect http://localhost:4200, Prometheus
http://localhost:9090, Grafana http://localhost:3000.

```powershell
curl.exe -s http://localhost:8000/healthz/
curl.exe -s http://localhost:8000/api/models/
```

Attendu : `{"status": "ok", "service": "aerosense-backend"}` puis un JSON avec
`model.source`, `model.version`, `model.name`, `model.sha256`, les classes
`["crack", "dent"]` et les limites `max_files` / `max_file_size`.
Dans la stack Docker, `model.source` vaut `registry` et `model.version` `v1`
si le registre local est présent dans `storage/` ; sinon `params` /
`version = null` avec un avertissement.

### Option B — Local sans Docker

Terminal 1 (backend, SQLite) :

```powershell
Set-Location backend
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Terminal 2 (frontend) :

```powershell
$env:BACKEND_API_URL = "http://localhost:8000"
streamlit run frontend/app.py
```

Dans ce mode, seules les pages lisant les artefacts et l'API sont disponibles
(pas de Prometheus/Grafana/Prefect/MLflow locaux sauf services lancés à part).

## 3. Parcours de démonstration dans le frontend

1. **Vue d'ensemble** : KPI du dataset (3 173 images, 7 106 annotations),
   état des services (backend, MLflow, Prefect), qualité des données (761
   éléments en revue), dernière évaluation (`yolo11n_baseline-2`, mAP50
   `0,068`, mAP50-95 `0,027`).
2. **Jeu de données** : tableau des splits `v2` (2 222 / 464 / 487 images),
   galerie d'images annotées avec boîtes `crack`/`dent`, contrôles qualité
   (324 groupes, manifeste candidat valide, `v3` non créée).
3. **Expériences** : run `yolo11n_baseline-2` (100 époques, meilleure époque
   95, mAP50 validation 0,224, mAP50-95 0,108), courbes `results.csv` et
   métriques d'évaluation sur le split de test gelé.
4. **Nouvelle prédiction** :
   - vérifier l'encart « Modèle déployé » (nom, version, SHA-256, classes) ;
   - téléverser une image de
     `data/processed/vision/aircraft_damage_detection_v2/test/images/` (par
     exemple la première image triée par nom) ;
   - conserver les seuils par défaut affichés puis cliquer sur **Lancer
     l'analyse** ;
   - observer la synthèse (nombre d'images, détections, confiance moyenne,
     détections par classe), les images annotées, le détail par détection et
     l'export JSON ;
   - vérifier que l'analyse apparaît dans l'historique sous l'encart
     « Historique des analyses » (sans image, car le backend ne conserve que
     le JSON).
5. **Rapports d'inférence** : consulter les rapports d'inférence produits sur
   le dataset (`runs/vision/predictions/yolo11n_baseline-2/predictions.json`),
   les confiances par classe et la galerie.
6. **Observabilité** (option Docker) : ouvrir Grafana
   http://localhost:3000 (dossier `AeroSense`, tableau de bord
   `AeroSense ML — Observabilité`, 15 panneaux) et vérifier dans Prometheus
   http://localhost:9090/targets que la cible `aerosense-backend` est `up`.

## 4. Vérifications API et CLI (démonstration technique)

### 4.1 Prédiction réelle via l'API

```powershell
$img = Get-ChildItem "data/processed/vision/aircraft_damage_detection_v2/test/images/*.jpg" |
  Sort-Object Name | Select-Object -First 1
curl.exe -s -X POST http://localhost:8000/api/predictions/ `
  -F "images=@$($img.FullName);type=image/jpeg" `
  -F "conf=0.25" -F "iou=0.7" -F "imgsz=640"
curl.exe -s "http://localhost:8000/api/predictions/history/?limit=5"
```

Attendu :

- réponse HTTP `201` avec `analysis_id`, `created_at`, `model` (nom, chemin,
  SHA-256, source, version), `config`, `stats` et `images` avec les détections
  `class_id`, `class_name`, `confidence`, `bbox_xyxy` et `processing_ms` ;
- sur la première image triée du split test avec le modèle `baseline-2` et ces
  seuils, des détections de classe `crack` sont attendues (l'artefact
  d'inférence du dataset en contient 2 pour cette image ; le nombre exact peut
  dépendre du modèle actif) ;
- l'historique expose la nouvelle analyse en tête ;
- aucun fichier image n'est créé sous `storage/api_predictions/` : seuls des
  fichiers `.json` y sont écrits par le backend.

### 4.2 Registre isolé (sans toucher au registre réel)

```powershell
python main.py models deploy runs/vision/yolo11n_baseline-2/weights/best.pt `
  --name demo-baseline-2 --notes "démo" --registry-dir storage/demo_registry
python main.py models current --registry-dir storage/demo_registry
python main.py models deploy runs/vision/yolo11n_baseline/weights/best.pt `
  --name demo-baseline-1 --registry-dir storage/demo_registry
python main.py models rollback --to v1 --dry-run --registry-dir storage/demo_registry
python main.py models rollback --to v1 --registry-dir storage/demo_registry
python main.py models list --registry-dir storage/demo_registry
```

Attendu : deux versions immuables `v1` puis `v2` dans `storage/demo_registry/`,
`--dry-run` n'écrit rien, le retour arrière réactive `v1` sans supprimer `v2`,
et l'historique du registre trace `deploy`/`rollback`. Le registre réel
`storage/model_registry/` n'est pas modifié.

### 4.3 Métriques et suivi

```powershell
python main.py metrics show --limit 5
curl.exe -s http://localhost:8000/api/metrics/
curl.exe -s http://localhost:8000/api/metrics/prometheus/
python main.py models current
```

Attendu : métriques locales agrégées par tâche et par prédiction, familles
`aerosense_*` exposées au format Prometheus, version active du registre
réel (`v1` par défaut).

## 5. Résultats attendus (repères)

| Élément | Valeur attendue |
| --- | --- |
| Dataset v2 | 3 173 images, 7 106 annotations (`crack` 3 797, `dent` 3 309), 13 labels vides |
| Groupes physiques | 324 groupes, 0 conflit bloquant, 1 groupe source traversant `train`/`valid` (`group_0149`) |
| Manifeste candidat | 2 230 / 468 / 475 images, 324 groupes, sans fuite (`is_valid = true`), `v3` non créée |
| Modèle `yolo11n_baseline-2` | 100 époques, meilleure époque 95, mAP50 validation 0,224, mAP50-95 validation 0,108 |
| Évaluation test gelée | précision 0,181, rappel 0,132, mAP50 0,068, mAP50-95 0,027 |
| Poids `best.pt` | 5 512 403 octets, SHA-256 `788a9b6e490d92dfe7465eb6cf170b396b3038d2e209bb0bd9ee0a9b1055d3f7` |
| Inférence API | CPU par défaut dans le backend Docker (`PREDICTION_DEVICE=cpu`) ; image en mémoire, rapport JSON seul persisté |

## 6. Limites et repli

- Si Docker n'est pas disponible : utiliser l'option B locale (backend SQLite
  + Streamlit) ; les pages dataset/expériences/rapports et l'API fonctionnent
  avec les artefacts présents.
- Si le modèle n'est pas présent (`runs/vision/yolo11n_baseline-2/weights/best.pt`
  ou registre altéré) : `/api/models/` et la page Nouvelle prédiction peuvent
  renvoyer `503` ; restaurer les poids depuis une sauvegarde ou le registre.
- La première prédiction CPU peut prendre plusieurs secondes (chargement du
  modèle en mémoire) ; les suivantes bénéficient du cache processus.
- Ne pas lancer d'entraînement pendant la démonstration sauf besoin explicite :
  un run réel dure ~52 minutes sur l'environnement RTX 2070 Max-Q documenté.
- Nettoyage : `docker compose down` (sans `-v`) ; conserver `storage/` et
  `runs/`. Le dossier `storage/demo_registry/` peut être conservé ou supprimé
  manuellement après la démonstration.
