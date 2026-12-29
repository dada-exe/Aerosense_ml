# Datasets, licences et protocole d'évaluation

Ce document recense les jeux de données présents dans `data/`, leurs licences
connues, les tables de métadonnées versionnées et le protocole de séparation et
d'évaluation appliqué aux pipelines vision et capteurs. Les fichiers sources sous
`data/raw/` ne sont jamais modifiés par le pipeline.

## 1. Données sources (`data/raw/`)

| Jeu de données | Chemin | Contenu observé | Licence connue | État d'utilisation |
| --- | --- | --- | --- | --- |
| Aircraft Damage Detection (Roboflow) | `data/raw/vision/Aircraft Damage Detection.yolov8/` | Images et annotations YOLOv8 `crack` / `dent` ; `data.yaml`, `README.roboflow.txt` | **CC BY 4.0** déclarée dans `data.yaml` (export Roboflow du 14/12/2026, workspace `diallos-workspace`, projet `aircraft-damage-detection-1j9qk-da2mo`) | Source du dataset préparé `v2` |
| CFRP — impact faible énergie (8 plis cross-ply) | `data/raw/vision/Datasets on CFRP specimens after low-velocity impact tests 8-layer cross-ply laminates/` | Images de surfaces impactées (`impacted surface image/`) et classeur `impact condition_c8.xlsx` | Aucun fichier de licence ni README trouvé localement | Non intégré au dataset YOLO `v2` ; à documenter (source, licence, conditions) avant tout usage ou redistribution |
| Émission acoustique — panneaux composites single-stiffener | `data/raw/sensors/Acoustic emission dataset of single-stiffener composite panels subjected to impact and run-to-failure fatigue loading/` | Features statistiques (`AE-Features (statistical features)/`), signaux bas niveau (`AE-Signals (low-level features)/`), figures | **CC BY 4.0** (`cc-by-4.0`) — Mendeley Data, TU Delft, 2022, créateur Morteza Moradi, DOI `10.17632/ys8r8m7bx2.1` (v2 `...2.2`, concept `10.17632/ys8r8m7bx2`) | Features AE converties en cache et utilisées pour la baseline temporelle et les modèles séquentiels CNN 1D/GRU ; signaux bas niveau inventoriés et sondés sans chargement du payload (10/10 tables `Signals`) — voir [capteurs_donnees.md](capteurs_donnees.md) |
| Vibration / SHM | `data/raw/sensors/vibration_shm/SHM_XB2.mat` | Fichier MATLAB `SHM_XB2.mat` (107 597 858 octets) | **GPL-3.0-or-later** déclarée sur Zenodo — Gabriele Dessena, Cranfield University, DOI de version `10.5281/zenodo.13867488` (concept `10.5281/zenodo.11635814`) | Chargé, validé et fenêtré (sans modèle ni fusion) ; empreinte MD5 locale identique au fichier Zenodo — voir [capteurs_donnees.md](capteurs_donnees.md) |

### Précisions et réserves

- **Attribution CC BY 4.0 obligatoire** pour le dataset Aircraft Damage
  Detection : conserver l'attribution Roboflow et la mention de licence lors
  de toute rediffusion ou publication de résultats dérivés.
- Le `README.roboflow.txt` source annonce 3 174 images ; le dataset préparé
  `v2` en contient **3 173**. L'écart n'est pas réinterprété ici et devra être
  expliqué si le dataset source est re-téléchargé.
- Le README source mentionne des *scratches*, mais les classes retenues et
  annotées sont uniquement `0: crack` et `1: dent`. Aucune classe
  supplémentaire ne doit être inventée ou réinterprétée automatiquement.
- **Licences des capteurs vérifiées auprès des dépôts d'origine** (API
  DataCite et Zenodo, 29/12/2026) : AE sous **CC BY 4.0** (attribution
  obligatoire) et `SHM_XB2.mat` sous **GPL-3.0-or-later** (conditions de
  partage copyleft à respecter). Aucun fichier de licence n'était présent dans
  `data/raw/`, ces preuves externes sont consignées dans
  [capteurs_donnees.md](capteurs_donnees.md) avec les DOI et empreintes.
- La licence du jeu **CFRP** n'est toujours **pas documentée** : elle doit être
  vérifiée auprès de la source d'origine avant toute publication ou
  redistribution. En l'absence de preuve, considérer ces données comme non
  rediffusables.
- Les licences hétérogènes des capteurs (CC BY 4.0 pour l'AE, GPL-3.0-or-later
  pour le SHM) ne doivent pas être confondues lors d'une éventuelle fusion ou
  redistribution.

## 2. Dataset préparé `v2`

Chemin : `data/processed/vision/aircraft_damage_detection_v2/`
(`data.yaml` avec `train/valid/test`, `nc: 2`, classes `crack` et `dent`).

| Split | Images | Labels | Boîtes `crack` | Boîtes `dent` | Annotations | Labels vides |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2 222 | 2 222 | 2 656 | 2 325 | 4 981 | 4 |
| `valid` | 464 | 464 | 550 | 493 | 1 043 | 7 |
| `test` | 487 | 487 | 591 | 491 | 1 082 | 2 |
| **Total** | **3 173** | **3 173** | **3 797** | **3 309** | **7 106** | **13** |

- Empreinte SHA-256 de `data.yaml` : `8a3d221c16caf36ab927b3056e74fee2b80bae9b7d46d96491c9beea94ceb366`.
- Validation structurelle : 0 erreur sur les 3 173 images / 7 106 annotations.
- Les 13 labels vides ne sont **jamais supprimés automatiquement** : ils
  peuvent correspondre à des images sans dommage et doivent être vérifiés.
- `v2` est une version historique **immuable** : ne pas l'écraser. La version
  `v3` n'est **pas créée** et ne doit l'être qu'après validation humaine du
  manifeste de split candidat.

## 3. Tables de métadonnées versionnées (`data/metadata/vision/`)

Schémas détaillés dans `data/metadata/vision/README.md`.

| Fichier | Rôle |
| --- | --- |
| `physical_groups.csv` | Liens manuels ou automatiques entre images d'un même matériel/avion et d'une même observation ; un lien automatique ne peut être qu'un quasi-doublon justifié par méthode, score et seuil |
| `grouping_decisions.csv` | Décisions humaines par paire (`merge`, `no_merge`, `review`) ; conflits bloquants refusés |
| `split_manifest.csv` | Manifeste candidat image par image (`image, source_split, new_split, group_id, ...`) ; un groupe ne peut traverser plusieurs splits |
| `split_manifest_summary.json` | Paramètres, empreintes SHA-256 des entrées, statistiques par split et validation |
| `annotation_corrections.csv` | Journal append-only des corrections humaines (`reviewed_by` obligatoire), vide de corrections à ce jour |

### Regroupement et split candidat (état vérifié)

- **324 groupes physiques** pour 3 173 images (175 groupes singleton, 149
  groupes multi-images), construits à partir de 4 039 paires quasi-doublons
  pHash retenues (distance de Hamming ≤ 2), de l'heuristique de nom de fichier
  et des tables manuelles ; 0 conflit bloquant.
- Le split source `v2` présente **1 fuite de groupe** : le groupe `group_0149`
  (27 images) est réparti entre `train` et `valid` (signalé dans
  `runs/vision/grouping_audit/grouping_report.json` et la file de revue).
- Le **manifeste candidat** (`split_manifest.csv`, SHA-256
  `5e22fab9036e0ed965518415a8ebcd71086ef8467349b40757072e7716f22c61`)
  répartit les groupes sans traversée de split (`validation.is_valid = true`,
  aucune erreur/avertissement) :

| Split candidat | Images | Groupes | `crack` | `dent` | Labels vides | Part images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2 230 | 244 | 2 645 | 2 306 | 9 | 70,28 % |
| `valid` | 468 | 35 | 582 | 505 | 2 | 14,75 % |
| `test` | 475 | 45 | 570 | 498 | 2 | 14,97 % |

- Paramètres de split : ratios cibles 0,70 / 0,15 / 0,15, `seed=42`,
  `restarts=8`, `max_iterations=500` ; l'objectif équilibre images, groupes,
  `crack`, `dent`, labels vides et boîtes petites/extrêmes.
- `python main.py build-dataset --version v3 --dry-run` a été validé en
  simulation sur le manifeste réel ; la matérialisation `v3` reste conditionnée
  à une validation humaine. Les résultats du modèle actuel (`v2`) ne
  bénéficient donc pas encore de ce split corrigé.

## 4. Audit des annotations

- **Anomalies géométriques** (`runs/vision/anomaly_audit/annotation_anomalies.csv`,
  seuils dans `params.yaml`) : 747 alertes, dont 321 `very_small_dimension`,
  225 `very_small_area`, 173 `extreme_aspect_ratio`, 26 `high_overlap`,
  2 `possible_duplicate`. Une alerte géométrique est un **signal à revoir**,
  jamais une preuve d'erreur ni un déclencheur de suppression automatique.
- **File de revue consolidée** (`runs/vision/annotation_review/annotation_review_queue.csv`) :
  761 éléments (747 géométriques, 14 sémantiques) — 41 priorité haute, 720
  priorité moyenne, répartis en train 594 / valid 104 / test 63.
- Toute correction doit passer par `annotation_corrections.csv`, avec
  relecteur humain, codes d'issue, ancienne/nouvelle valeur et justification.
  Aucune correction automatique n'est appliquée.

## 5. Protocole d'évaluation

1. **Séparation par groupes** : construire les groupes physiques, vérifier
   l'absence de groupe traversant les splits, geler le manifeste (empreinte
   SHA-256 enregistrée).
2. **Entraînement** sur `train` uniquement ; la sélection de modèle et l'arrêt
   précoce utilisent `valid` uniquement.
3. **Test gelé** : `test` ne sert **jamais** au réglage d'hyperparamètres ni à
   la sélection de modèle ; il est évalué une fois pour le rapport final.
4. **Traçabilité** : chaque évaluation enregistre le modèle (chemin, SHA-256),
   le `data.yaml` (SHA-256), le split, les seuils et les métriques dans
   `runs/vision/evaluation/<nom>.json`.

Configuration d'évaluation par défaut (`params.yaml`, section `evaluation`) :
`split: test`, `imgsz: 640`, `batch: 8`, `device: "0"`, `workers: 0`,
`conf: 0.001`, `iou: 0.6`, `plots: true`, `save_json: false`. Métriques
rapportées : précision, rappel, `mAP50`, `mAP50-95`, `fitness` (mAP50-95) et
temps moyens de prétraitement/inférence/post-traitement.

Commande de planification (aucune exécution sans `--execute`) :

```powershell
python main.py evaluation plan
python main.py evaluation run --execute   # uniquement dans un environnement équipé (GPU recommandé)
```

Limites du protocole actuel :

- le modèle `yolo11n_baseline-2` a été entraîné et évalué sur `v2`, dont le
  split source présente la fuite de groupe `group_0149` ; le split candidat
  sans fuite (`v3`) n'est pas encore matérialisé ni utilisé pour réentraîner ;
- l'évaluation de performance complète ne couvre que la vision ; côté
  capteurs, un protocole expérimental existe pour les features AE (cible proxy
  début/fin de vie, split par spécimen) mais aucun protocole validé n'existe
  encore pour la vibration SHM ni pour la fusion multimodale ;
- les métriques de test sont faibles (voir `rapport_scientifique.md`) et ne
  doivent pas être présentées comme un niveau de performance exploitable en
  production.
