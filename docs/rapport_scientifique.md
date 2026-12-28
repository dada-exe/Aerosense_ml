# Rapport scientifique — AeroSense_ML (état au 28 décembre 2026)

Ce rapport résume la méthodologie, les expériences réalisées, les résultats
mesurés et les limites du prototype. Il s'appuie exclusivement sur les
artefacts présents dans le dépôt (`runs/vision/`, `data/metadata/vision/`) et
sur l'environnement documenté dans le `ReadME`. Les éléments non réalisés
(pipelines temporels, fusion multimodale, validation humaine du dataset `v3`,
évaluation de performance complète) sont explicitement distingués.

## 1. Contexte et objectifs

AeroSense_ML vise l'inspection visuelle assistée par IA de dommages
structurels (fissures, bosses) et, à terme, l'analyse conjointe de signaux
capteurs (émission acoustique, vibration). Le prototype couvre aujourd'hui :

- la qualité et la traçabilité des données vision ;
- la séparation par groupes physiques pour limiter les fuites ;
- une baseline de détection d'objets YOLO11n suivie et évaluée ;
- une plateforme applicative (API Django, frontend Streamlit, registre local,
  observabilité, orchestration Prefect/Docker).

## 2. Données et méthodologie

### 2.1 Dataset vision

Dataset source Roboflow **Aircraft Damage Detection** (licence déclarée
CC BY 4.0), 2 classes (`0: crack`, `1: dent`), préparé en version `v2`
immuable : 3 173 images et 7 106 annotations (3 797 `crack`, 3 309 `dent`),
13 labels vides. Splits `v2` : train 2 222 / valid 464 / test 487 images.
Détail complet dans `datasets_licences_protocole.md`.

### 2.2 Contrôle qualité

1. **Validation structurelle** : 0 erreur sur les 3 173 images et 7 106
   annotations (format YOLO, classes, coordonnées, correspondances
   image/label).
2. **Détection d'anomalies géométriques** : 747 alertes (321 très petite
   dimension, 225 très petite aire, 173 rapport d'aspect extrême, 26
   chevauchements élevés, 2 doublons probables). Ces alertes sont des signaux
   de revue, pas des suppressions automatiques.
3. **File de revue consolidée** : 761 éléments (747 géométriques, 14
   sémantiques), 41 en priorité haute, 720 en priorité moyenne. Les
   corrections humaines sont consignées dans un journal append-only
   (`annotation_corrections.csv`, vide à ce jour) ; aucun label n'a été modifié
   automatiquement.
4. **Regroupement physique** : 324 groupes (175 singletons, 149 groupes
   multi-images) à partir de 4 039 paires quasi-doublons pHash (distance ≤ 2),
   de l'heuristique de nom de fichier et des décisions manuelles ; 0 conflit
   bloquant.
5. **Fuite résiduelle du split source** : le split `v2` place 27 images du
   groupe `group_0149` à la fois dans `train` et `valid`. Le **manifeste
   candidat** reconstruit par groupes (2 230 / 468 / 475 images ;
   `seed=42`, ratios cibles 0,70/0,15/0,15) ne présente aucune traversée de
   groupe (`is_valid = true`), mais la version `v3` correspondante **n'est pas
   matérialisée** : elle attend une validation humaine.

### 2.3 Protocole expérimental

- Entraînement sur `train`, sélection du modèle et arrêt précoce sur `valid`,
  évaluation finale unique sur `test` gelé ; le test n'est pas utilisé pour
  choisir les hyperparamètres.
- Traçabilité systématique : `params.yaml` (SHA-256), `data.yaml` (SHA-256),
  manifeste de split (SHA-256), poids du modèle (SHA-256), paramètres
  effectifs, métriques et temps.
- Suivi local JSON sous `runs/vision/experiments/` et journalisation MLflow
  optionnelle (expérience `aerosense-vision`).

## 3. Expérience réalisée : baseline YOLO11n

### 3.1 Configuration

Run `yolo11n_baseline-2` (`runs/vision/yolo11n_baseline-2/`), modèle de départ
`yolo11n.pt`, dataset `v2` :

| Paramètre | Valeur |
| --- | --- |
| Époques | 100 (reprise depuis `last.pt` après interruption, `resume=True`) |
| Taille d'image | 640 |
| Batch | 8 |
| Device | `0` (GPU CUDA) |
| Workers | 0 |
| Patience | 20 |
| Seed / déterminisme | 42 / `deterministic=True` |
| AMP / cache | `True` / `False` |
| Optimiseur | `auto` (AdamW effectif dans `args.yaml`) |
| Durée enregistrée | 3 094,78 s (~51,6 min) |
| Environnement | Windows 11, Python 3.13.15, PyTorch 2.6.0+cu124, Ultralytics 8.4.239, NVIDIA RTX 2070 Max-Q 8 Go |

L'empreinte SHA-256 du fichier `weights/best.pt` (5 512 403 octets) est
`788a9b6e490d92dfe7465eb6cf170b396b3038d2e209bb0bd9ee0a9b1055d3f7`.

### 3.2 Résultats de validation (meilleure époque : 95)

| Métrique | Valeur |
| --- | ---: |
| Precision | 0,4019 |
| Recall | 0,2703 |
| mAP50 | 0,2236 |
| mAP50-95 | 0,1080 |

Époque finale (100) : precision 0,4142, recall 0,2534, mAP50 0,2166,
mAP50-95 0,1044. Les métriques par classe communiquées dans le `ReadMe`
(validation) sont : `crack` mAP50 0,1560 / mAP50-95 0,0903 ; `dent` mAP50
0,2911 / mAP50-95 0,1255.

### 3.3 Évaluation sur le split de test gelé

Rapport `runs/vision/evaluation/yolo11n_baseline-2.json` : split `test`,
`imgsz=640`, `batch=8`, `device="0"`, `workers=0`, `conf=0.001`, `iou=0.6`,
`plots=true`, `save_json=false`, `data.yaml` SHA-256
`8a3d221c...ceb366`.

| Métrique | Valeur |
| --- | ---: |
| Precision | 0,1814 |
| Recall | 0,1316 |
| mAP50 | 0,0681 |
| mAP50-95 | 0,0269 |
| Fitness | 0,0269 |
| Prétraitement | 1,14 ms |
| Inférence | 30,67 ms |
| Post-traitement | 2,81 ms |

Les temps de vitesse sont les moyennes par image rapportées par Ultralytics
lors de la validation sur l'environnement GPU décrit ci-dessus ; ils ne
préjugent pas de la latence de l'API conteneurisée en CPU (un essai local
antérieur sur CPU a mesuré ~7,3 s pour 2 images au premier appel, chargement
du modèle inclus).

## 4. Interprétation et limites

1. **Performance faible** : mAP50-95 de 0,027 sur le test, très inférieur à la
   validation (0,108). Le modèle n'est pas exploitable tel quel pour une
   décision industrielle ; il sert de baseline reproductible.
2. **Écart validation/test** : plusieurs causes plausibles (fuite de groupe
   `group_0149` dans `v2`, différence de distribution, bruit d'annotation,
   petite taille du split test), non départageables avec les expériences
   actuelles. Une seule baseline et une seule graine ont été évaluées : aucune
   conclusion causale ne peut être tirée.
3. **Qualité des annotations** : 761 éléments en revue, dont 41 en priorité
   haute ; aucune correction humaine n'a encore été intégrée, donc la vérité
   terrain peut contenir du bruit.
4. **Split corrigé non exploité** : le manifeste candidat sans fuite existe,
   mais `v3` n'est pas créée et le modèle n'a pas été réentraîné dessus.
5. **Périmètre modal** : seuls la vision et YOLO11n sont évalués. Les jeux de
   données d'émission acoustique et de vibration sont présents mais aucun
   pipeline temporel, baseline capteur ou fusion multimodale n'est livré ni
   évalué. Les licences de ces jeux ne sont pas documentées localement.
6. **Environnement** : entraînement et évaluation sur un seul GPU 8 Go
   (RTX 2070 Max-Q) ; pas d'entraînement GPU conteneurisé ; inférence Docker en
   CPU uniquement ; pas de test de charge ni de mesure de latence à grande
   échelle.
7. **Reproductibilité partielle** : les chemins absolus dans certains
   artefacts JSON reflètent la machine d'exécution ; les SHA-256 et les
   paramètres permettent de vérifier l'intégrité, mais `data/` n'est pas
   entièrement versionné dans Git.

## 5. Perspectives

1. Faire valider humainement le manifeste candidat, matérialiser `v3`, puis
   réentraîner et réévaluer la baseline sur `v3` (protocole identique).
2. Prioriser la revue des annotations (41 éléments haute priorité) et mesurer
   l'impact des corrections sur les métriques.
3. Tester plusieurs seeds/architectures/configurations sur `valid` uniquement,
   avec analyse d'incertitude.
4. Documenter les licences et métadonnées des capteurs, puis construire les
   baselines temporelles et la fusion multimodale.
5. Compléter les tests d'intégration et de bout en bout ainsi que les mesures
   de performance (CPU/GPU, latence API, mémoire) pour la soutenance.
