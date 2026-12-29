# Capteurs — données, pipeline, baseline et modèles séquentiels (Phase 4, partielle)

Ce document décrit le volet capteurs d'AeroSense_ML livré à ce jour :
exploration des sources, cache standardisé pour les features d'émission
acoustique (AE), chargement/validation du fichier SHM, fenêtrage générique,
séparation par spécimen, baseline temporelle et modèles séquentiels CNN 1D /
GRU. Il distingue les faits vérifiés localement des informations encore non
documentées dans les sources consultées ou non décodées.

## 1. Périmètre livré et limites

| Élément | État |
| --- | --- |
| Exploration des fichiers et métadonnées | Livré : inventaire, tailles, formats, empreintes SHA-256, dimensions, validité numérique |
| Cache AE Features standardisé | Livré : conversion MATLAB des tables `Features_*.mat` vers matrices `.mat` v7 + manifeste JSON |
| Chargement/validation SHM | Livré : `SHM_XB2.mat` chargé avec conservation des FRF complexes ; provenance et licence vérifiées (Zenodo) |
| Fenêtrage | Livré pour les signaux numériques génériques et le décompte de fenêtres SHM |
| Séparation sans fuite par spécimen | Livré pour la baseline AE et les modèles séquentiels |
| Normalisation apprise sur train uniquement | Livré : `StandardScaler` pour la baseline, `RobustScaler` + rognage pour les séquences, ajustés sur `train` seulement |
| Baseline simple | Livré : régression logistique début/fin de vie sur les features AE |
| Évaluation par condition | Livré sur le split `test` de la baseline AE et des modèles séquentiels |
| Suivi d'expériences | JSON local systématique ; envoi MLflow optionnel validé contre le serveur MLflow Docker actif (expérience `aerosense-sensors`) |
| Signaux AE bas niveau (`Signals_*.mat`) | Inventoriés et sondés sans chargement du payload : 10/10 tables `Signals` détectées (≈ 9,36 Go, 7 fichiers v5 + 3 v7.3) ; contenu MCOS non décodé |
| Modèles séquentiels CNN 1D et GRU | Livrés et exécutés sur le cache AE (séquences de 8 fenêtres début/fin de vie) |
| Temps-fréquence | Non commencé |
| Fusion multimodale vision + capteurs | Non commencée ; aucune correspondance fiable n'est établie |

Les cases correspondantes du `ReadME` ne sont cochées que pour les éléments
effectivement livrés.

## 2. Données sources et métadonnées vérifiées

### 2.1 Émission acoustique — features statistiques

Dossier source : `data/raw/sensors/Acoustic emission dataset of single-stiffener composite panels subjected to impact and run-to-failure fatigue loading/AE-Features (statistical features)/`.

- 10 fichiers `Features_<condition>Cycle.mat`, 12 spécimens par condition, soit
  **120 runs** et **124 387 fenêtres** au total.
- 201 colonnes de features par fenêtre (les 201 variables exportées par
  `export_ae_features.m`), première colonne source `Time_Cycle_`.
- 0 valeur non finie dans les features et les cycles.
- Les cycles enregistrés sont **non décroissants** : plusieurs fenêtres peuvent
  partager le même cycle, surtout en fin de vie (par exemple
  `LW1000Int100/sample_01` contient 28 valeurs de cycle dupliquées, jusqu'à 10
  fenêtres pour le cycle 152500).
- Les conditions sont encodées dans le nom de fichier, de la forme `LW<n>Int<n>`.
  La description officielle du jeu de données (DataCite, DOI
  `10.17632/ys8r8m7bx2.1`) précise que `LW` est la longueur de fenêtre
  (*window length*) et `Int` l'intervalle (*interval*), exprimés en cycles de
  chargement ; les 10 combinaisons portent sur 100, 500, 1 000 et 5 000 cycles.

| Condition | Fichiers | Spécimens | Fenêtres | Taille source (octets) |
| --- | ---: | ---: | ---: | ---: |
| `LW1000Int100` | 1 | 12 | 26 417 | 54 335 227 |
| `LW1000Int1000` | 1 | 12 | 2 649 | 3 817 250 |
| `LW1000Int500` | 1 | 12 | 5 288 | 7 430 765 |
| `LW100Int100` | 1 | 12 | 23 005 | 31 677 793 |
| `LW5000Int100` | 1 | 12 | 27 486 | 55 153 203 |
| `LW5000Int1000` | 1 | 12 | 2 753 | 3 971 595 |
| `LW5000Int500` | 1 | 12 | 5 500 | 14 569 735 |
| `LW5000Int5000` | 1 | 12 | 557 | 4 335 024 |
| `LW500Int100` | 1 | 12 | 25 603 | 33 751 573 |
| `LW500Int500` | 1 | 12 | 5 129 | 7 236 149 |
| **Total** | **10** | **120 runs** | **124 387** | — |

**Informations encore non documentées** dans les sources consultées : unités
exactes des features et de `Time_Cycle_`, fréquence d'échantillonnage des
formes d'onde AE, positions des capteurs et définition officielle d'une cible
de défaillance ou de durée de vie restante (RUL). La provenance et la licence
sont désormais documentées (section 2.4). Les fichiers ne contiennent pas de
colonne de label de défaillance ; seul le cycle et le nom de condition sont
disponibles.

### 2.2 Émission acoustique — signaux bas niveau

Dossier source : `.../AE-Signals (low-level features)/`.

- 10 fichiers `Signals_<condition>Cycle.mat`, taille totale
  **9 358 652 744 octets** (≈ 9,36 Go) ; trois dépassent 1 Go et un dépasse
  5 Go.
- Formats vérifiés par en-tête : **7 fichiers MATLAB v5** et **3 fichiers
  MATLAB v7.3 (HDF5)** (`LW1000Int100`, `LW5000Int100`, `LW5000Int500`).
- Structure observée lors d'une exploration MATLAB antérieure : un tableau
  `Signals` par condition, 12 lignes de spécimens, chaque spécimen contenant
  des tables `AE_Variables` avec des fenêtres et des événements par colonne
  (`Time_Cycle_`, `Amplitude`, `Rise_time`, `Energy`, `Counts`, `Duration`,
  `RMS`).
- **Sonde sélective implémentée** (`probe_ae_signal_file` dans
  `sensor_data.py`, appelée par `discover_ae_signal_files` et
  `sensors explore`) : elle lit uniquement l'en-tête du premier élément MAT v5
  (compressé, 81 octets dans les fichiers réels, plafond de sécurité 1 Mio) ou
  les attributs/clés racine HDF5 (`h5py`) ; elle ne parcourt jamais `#refs#`,
  ne décompresse pas le payload et n'appelle jamais MATLAB. Résultat réel :
  **10/10 fichiers** exposent une variable `Signals` de classe `table`
  (7 objets opaques `MCOS` v5 et 3 datasets HDF5 `MATLAB_class=table`,
  `MATLAB_object_decode=3`), avec `payload_loaded=false`. Pour les fichiers v5,
  seule la taille compressée déclarée du second élément est lue dans son
  en-tête. La sonde v7.3 nécessite `h5py` (disponible sur l'hôte de
  développement) ; en son absence, l'erreur est consignée par fichier sans
  interrompre l'exploration.
- Le **contenu** de ces tables (fenêtres/événements par spécimen) n'est pas
  décodé par le pipeline : le payload MCOS n'est jamais chargé et aucun modèle
  ne l'exploite. Un décodeur sélectif des données devra précéder toute
  exploitation.

### 2.3 Vibration / SHM

Fichier source : `data/raw/sensors/vibration_shm/SHM_XB2.mat`
(107 597 858 octets, format MATLAB v5).

| Élément | Valeur vérifiée |
| --- | --- |
| `fs` | 128 Hz (fréquence d'échantillonnage) |
| `t` | 149 185 échantillons, de 0 à 1165,5 s (secondes) |
| `signal` | `(149185, 9, 4)`, accélération en m s⁻², 9 canaux accéléromètres × 4 scénarios, valeurs finies |
| `freq` | 74 593 points, de 0 à 63,9996 Hz |
| `FRF` | `(74593, 8, 4)`, **complexe** (accélérances), valeurs finies |
| `FRF_noise` | `(74593, 8, 4)`, **complexe** (données non filtrées), valeurs finies |
| `modal` | `(10, 3, 4, 3)`, valeurs finies : `m=1` fréquence naturelle (Hz), `m=2` taux d'amortissement, `m=3:10` composantes de déformée modale ; 3 modes × 4 scénarios × 3 algorithmes (`LF`, `FRVF`, `N4SID`) |
| Scénarios | 4 : baseline non endommagé (3,024 kg) et 3 cas avec masses ajoutées (masses en g et positions en mm détaillées dans le PDF) |
| Excitation | balayage sinusoïdal linéaire 2–25 Hz d'une durée de 20 min |
| Accéléromètres | 9 capteurs (Table 2 du PDF : PCB 352C23 canal 0, PCB 356A16 1R/2R, Isotron 7251A 1L/2L/3L, PCB 356A45 3R, Brüel & Kjær 4507-002 4R/4L) |
| Fenêtres SHM (2 s, chevauchement 0,5) | 256 échantillons/fenêtre, pas de 128, **1 164 fenêtres** |

Les parties réelles et imaginaires de `FRF` et `FRF_noise` sont conservées en
`complex128` ; elles ne sont pas tronquées en réels.

Sémantique des axes et unités vérifiée dans le PDF d'accompagnement Zenodo
`XB-2_SHM_Dataset.pdf` (empreinte MD5 identique à la publication Zenodo) :
les axes de `signal` sont temps × canal accéléromètre × scénario ; ceux de
`FRF`/`FRF_noise` sont fréquence × canal FRF × scénario (les tableaux locaux
ont 8 canaux FRF et 9 canaux accéléromètre ; le PDF ne détaille pas la
correspondance exacte entre les 8 canaux FRF et les 9 identifiants, à ne pas
inventer) ; `modal` est indexé par grandeur × mode × scénario × algorithme.
Les positions des capteurs figurent dans la Figure 1 du PDF (reprise de
l'article `10.3390/aerospace9080438`) et ne sont pas recopiées dans le dépôt ;
l'unité des FRF (accélérances) n'est pas explicitée dans le PDF.

### 2.4 Licences et provenance

Aucun fichier de licence ni README n'a été trouvé dans les dossiers capteurs
locaux ; les licences et provenances ont été vérifiées auprès des dépôts
d'origine via leurs API (DataCite, Zenodo) le 29/12/2026 :

- **Émission acoustique (features et signaux)** : dataset « Acoustic emission
  dataset of single-stiffener composite panels subjected to impact and
  run-to-failure fatigue loading », TU Delft / Mendeley Data, 2022, créateur
  Morteza Moradi, DOI `10.17632/ys8r8m7bx2.1` (version 2 `...2.2`, concept
  `10.17632/ys8r8m7bx2`). Licence déclarée : **CC BY 4.0** (`cc-by-4.0`,
  `https://creativecommons.org/licenses/by/4.0/legalcode`). Attribution
  obligatoire en cas de réutilisation ou publication de résultats dérivés.
  La description officielle confirme le chargement en fatigue
  compression-compression jusqu'à rupture, les défauts pré-encastrés
  (disbond) et impact localisé, les features bas niveau (amplitude, rise
  time, duration, energy, counts, RMS) et le fenêtrage `LW`/`Int` en cycles.
- **Vibration / SHM** : `SHM_XB2.mat` correspond exactement (MD5
  `6b65845e0fdfc2398929dad227697694`, 107 597 858 octets) au fichier du dataset
  « Dataset: Structural Health Monitoring of a Flexible Wing », Gabriele
  Dessena, Cranfield University, publié sur Zenodo le 2024-10-01 (version 2
  DOI `10.5281/zenodo.13867488`, concept `10.5281/zenodo.11635814`, version 1
  `10.5281/zenodo.12802077`). Licence déclarée sur Zenodo :
  **GPL-3.0-or-later** (`gpl-3.0-or-later`). Le PDF d'accompagnement demande de
  citer l'article `10.1108/AEAT-06-2024-0178` et le dataset. Les conditions de
  partage de cette licence copyleft doivent être respectées en cas de
  redistribution.

La licence du jeu **CFRP** (vision) reste inconnue et n'est pas couverte par
ces vérifications ; voir `datasets_licences_protocole.md`.

## 3. Commandes du pipeline capteurs

Toutes les commandes se lancent depuis la racine du dépôt ; les valeurs par
défaut sont dans la section `sensors` de `params.yaml`.

```powershell
# Afficher le plan de conversion sans écrire ni lancer MATLAB
python main.py sensors prepare --dry-run

# Convertir les tables AE Features brutes vers le cache standardisé
python main.py sensors prepare

# Inventorier les sources et valider le cache AE + le SHM
python main.py sensors explore

# Afficher le plan de la baseline sans entraîner
python main.py sensors baseline plan

# Entraîner, évaluer, écrire le rapport et le suivi JSON local
python main.py sensors baseline run --execute --no-mlflow

# Afficher le plan d'un modèle séquentiel sans entraîner
python main.py sensors sequence plan --architecture cnn1d

# Entraîner et évaluer le modèle séquentiel (CNN 1D ou GRU)
python main.py sensors sequence run --execute --no-mlflow --architecture cnn1d
python main.py sensors sequence run --execute --no-mlflow --architecture gru --name ae_phase_gru
```

Options utiles de `sensors baseline run` : `--name`, `--output`, `--overwrite`,
`--tracking-dir`, `--mlflow-uri`, `--mlflow-experiment`, `--no-mlflow`.
Sans `--execute`, la commande reste en mode plan. `sensors sequence plan|run`
accepte en plus `--architecture cnn1d|gru` et `--device cpu|auto|cuda`.

### 3.1 Préparation du cache AE

Les fichiers bruts contiennent des objets MATLAB `table` (MCOS) que SciPy ne
lit pas directement. `sensors prepare` lance le script MATLAB
`ml/prefect/temporal/matlab/export_ae_features.m` (MATLAB requis, ou option
`--matlab`) qui exporte :

- `data/processed/sensors/ae_features/<condition>/sample_<NN>.mat` avec
  `features` et `time_cycle` numériques ;
- `data/processed/sensors/ae_features/feature_names.txt` ;
- `data/processed/sensors/ae_features/manifest.json` avec les empreintes
  SHA-256 des sources et des fichiers exportés, les nombres de fenêtres et les
  bornes de cycles.

Le cache est validé après conversion (dimensions 201 features, cycles non
décroissants, valeurs finies, cohérence des conditions et manifeste). Un cache
déjà valide n'est pas reconverti sans `--force`. **Aucun fichier brut n'est
modifié.** Le manifeste du run local de référence a pour SHA-256
`c2a77b12c33f65b30330589e58bacf008ea8f1b0d86d0e2038203f0c56473901`.

### 3.2 Exploration et fenêtrage SHM

`sensors explore` écrit
`runs/sensors/exploration/sensor_exploration.json` (inventaire AE Features,
inventaire AE Signals avec sonde sélective des métadonnées sans chargement du
payload, résumé SHM, fenêtrage et validation du cache). Le fenêtrage générique
`window_signal` découpe un signal 1D ou `(échantillons, canaux)` en fenêtres
glissantes avec chevauchement contrôlé.

## 4. Baseline temporelle AE

### 4.1 Définition de la cible (proxy temporel)

Aucun label externe de défaillance ou de RUL n'étant disponible, la cible est
un **proxy temporel** explicite :

- pour chaque run `(condition, spécimen)`, les cycles sont normalisés par le
  dernier cycle observé du run ;
- `early_life` : cycles normalisés `<= 0.2` ;
- `late_life` : cycles normalisés `>= 0.8` ;
- les fenêtres intermédiaires sont exclues.

Cette cible mesure une distinction début/fin de l'enregistrement, pas une
prédiction validée de défaillance. Elle est documentée dans le rapport JSON
(`label_definition`).

### 4.2 Protocole sans fuite

- Split **par spécimen** (tous runs et conditions confondus) : un même
  spécimen n'apparaît jamais dans deux splits. Avec les ratios par défaut
  `0.67 / 0.16 / 0.17` et `seed=42`, les 12 spécimens donnent :
  - `train` : `[1, 3, 4, 6, 7, 8, 10, 12]` (8 spécimens) ;
  - `valid` : `[5, 11]` (2 spécimens) ;
  - `test` : `[2, 9]` (2 spécimens).
- Normalisation `StandardScaler` ajustée **uniquement sur `train`**, puis
  appliquée à `valid` et `test`.
- Modèle : régression logistique `lbfgs`, `max_iter=1000`,
  `class_weight="balanced"`, `random_state=42`.
- Les métriques sont calculées fenêtre par fenêtre ; plusieurs fenêtres
  proviennent d'un même run et ne sont pas des observations indépendantes.
  Les résultats sont donc à interpréter avec prudence.

### 4.3 Résultats du run local de référence

Dataset après exclusion du milieu de vie : 49 724 fenêtres (22 147 début,
27 577 fin) issues des 120 runs, 201 features.

| Split | Fenêtres | Accuracy | Balanced accuracy | F1 `late` | ROC-AUC | Baseline majoritaire |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 40 142 | 0,9679 | 0,9688 | 0,9705 | 0,9942 | 0,5501 |
| `valid` | 3 250 | 0,6945 | 0,6940 | 0,7233 | 0,7798 | 0,5729 |
| `test` | 6 332 | 0,5591 | 0,6030 | 0,4418 | 0,6332 | 0,5736 |

Sur `test`, la matrice de confusion est `[[2435, 265], [2527, 1105]]` :
le rappel de la classe `late_life` est de 0,3042 seulement. L'accuracy de
test (0,5591) est **inférieure** à celle de la classe majoritaire (0,5736) et
le score chute fortement par rapport au train : la baseline ne généralise pas
suffisamment aux spécimens tenus à l'écart.

Détail par condition sur `test` (les conditions sont évaluées séparément, sans
réentraînement) :

| Condition | Fenêtres | Accuracy | F1 `late` | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| `LW1000Int100` | 1 367 | 0,5530 | 0,3920 | 0,6203 |
| `LW1000Int1000` | 137 | 0,5182 | 0,3529 | 0,5572 |
| `LW1000Int500` | 272 | 0,5404 | 0,3842 | 0,6117 |
| `LW100Int100` | 986 | 0,4645 | 0,3788 | 0,6280 |
| `LW5000Int100` | 1 526 | 0,6350 | 0,5497 | 0,6295 |
| `LW5000Int1000` | 153 | 0,6209 | 0,5246 | 0,6101 |
| `LW5000Int500` | 305 | 0,6295 | 0,5425 | 0,6239 |
| `LW5000Int5000` | 30 | 0,5667 | 0,4348 | 0,5848 |
| `LW500Int100` | 1 298 | 0,5370 | 0,4067 | 0,6515 |
| `LW500Int500` | 258 | 0,5349 | 0,4000 | 0,6240 |

### 4.4 Interprétation et limites

- Le très bon score d'entraînement et la chute sur `valid`/`test` indiquent un
  sur-ajustement ou une forte dépendance au spécimen ; le split `test` ne
  contient que deux spécimens, ce qui rend l'estimation très instable.
- La cible est un proxy de position dans le temps, pas une vérité terrain de
  défaillance ; les résultats ne doivent pas être présentés comme une
  prédiction de RUL ou de rupture.
- Aucune métrique par « matériel » n'est produite car les identifiants
  matériels ne sont pas documentés ; seule la condition expérimentale est
  disponible.
- Les features proviennent d'un traitement amont non reproduit ici ; leurs
  unités et leur chaîne de calcul restent à documenter.
- Les signaux AE bas niveau (seulement inventoriés et sondés sans chargement
  du payload) et les FRF SHM ne sont pas encore exploités par un modèle ;
  aucune fusion multimodale n'est revendiquée.

## 5. Modèles séquentiels CNN 1D et GRU

### 5.1 Séquences et protocole sans fuite

Les modèles séquentiels reprennent exactement la cible proxy début/fin de vie
de la baseline (`cycle / dernier cycle observé`, `early <= 0,2`,
`late >= 0,8`, milieu exclu). Pour chaque run et chaque phase, les fenêtres
consécutives sont découpées en séquences de longueur fixe
(`sequence_length: 8`, `stride: 8`) sans jamais mélanger début et fin de vie.

- Les runs trop courts pour produire au moins une séquence sont ignorés et
  comptés dans le rapport : **113 runs utilisés sur 120**, 7 ignorés.
- Dataset réel : **6 098 séquences** (2 714 début, 3 384 fin), soit
  48 784 fenêtres, 201 features.
- Split **par spécimen**, identique à la baseline : `train`
  `[1, 3, 4, 6, 7, 8, 10, 12]` (4 936 séquences), `valid` `[5, 11]`
  (387 séquences), `test` `[2, 9]` (775 séquences).
- Normalisation `RobustScaler` ajustée **uniquement sur les fenêtres des
  séquences `train`** (4 936 séquences × 8 fenêtres), puis appliquée à
  `valid` et `test`. Les valeurs transformées sont rognées dans
  `[-feature_clip, +feature_clip]` (`feature_clip: 10.0`) puis converties en
  `float32`.
- Architectures PyTorch (logit unique, dropout 0,1) :
  - `cnn1d` : deux convolutions 1D (`kernel_size=3`, `padding=1`,
    `hidden_size=32`), ReLU, pooling moyenne + maximum, tête linéaire ;
  - `gru` : GRU (`input_size=201`, `hidden_size=32`), dernier état caché,
    tête linéaire.
- Entraînement : `AdamW`, `learning_rate=0.001`, `weight_decay=0.0001`,
  perte `BCEWithLogitsLoss`, `batch_size=32`, `grad_clip=1.0` (clipping de la
  norme des gradients), 30 époques maximum, arrêt précoce si la perte de
  validation ne s'améliore pas pendant 5 époques, restauration du meilleur
  état selon `valid_loss`.
- Le split `test` n'est évalué qu'une fois, après sélection et restauration du
  meilleur état. Le device des runs de référence est `cuda` (option
  `--device auto` sur un hôte où CUDA est disponible ; la valeur par défaut de
  `params.yaml` reste `cpu`).

### 5.2 Résultats réels sur le cache AE

Rapports : `runs/sensors/sequence/ae_phase_cnn1d.json` (SHA-256
`d9924305239e8705ec4be646badf5698cb5ea2f58d52b062c830e1ca8dfec85d`) et
`runs/sensors/sequence/ae_phase_gru.json` (SHA-256
`71e8f031cb5ff4bec7e17ca8a5c53df5f5b91449e8db02676c8040b4b54cd097`).

| Modèle | Paramètres | Meilleure époque | Époques exécutées | Arrêt précoce | Durée fit (s) |
| --- | ---: | ---: | ---: | --- | ---: |
| CNN 1D | 22 497 | 1 | 6 | oui | 10,18 |
| GRU | 22 593 | 1 | 6 | oui | 10,06 |

| Modèle | Split | Accuracy | Balanced accuracy | F1 `late` | ROC-AUC | Baseline majoritaire |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline logistique | `test` | 0,5591 | 0,6030 | 0,4418 | 0,6332 | 0,5736 |
| CNN 1D | `train` | 0,9686 | 0,9684 | 0,9714 | 0,9936 | 0,5504 |
| CNN 1D | `valid` | 0,6331 | 0,6327 | 0,6651 | 0,7371 | 0,5736 |
| CNN 1D | `test` | 0,6090 | 0,6529 | 0,5121 | 0,7180 | 0,5742 |
| GRU | `train` | 0,9550 | 0,9558 | 0,9587 | 0,9905 | 0,5504 |
| GRU | `valid` | 0,6408 | 0,6387 | 0,6760 | 0,7488 | 0,5736 |
| GRU | `test` | 0,5910 | 0,6368 | 0,4795 | 0,7874 | 0,5742 |

Détail sur `test` :

- CNN 1D : matrice de confusion `[[313, 17], [286, 159]]`, rappel `late`
  0,3573, précision `late` 0,9034.
- GRU : matrice de confusion `[[312, 18], [299, 146]]`, rappel `late`
  0,3281, précision `late` 0,8902.

Les deux modèles séquentiels dépassent la baseline logistique sur `test` en
accuracy, balanced accuracy, F1 `late` et ROC-AUC. L'amélioration reste
cependant limitée et à nuancer :

- la meilleure époque de validation est la première dans les deux cas, et
  l'arrêt précoce intervient à l'époque 6 : le train atteint déjà une accuracy
  > 0,95 alors que la perte de validation remonte ensuite, ce qui indique un
  sur-ajustement rapide aux spécimens d'entraînement ;
- le rappel de la classe `late_life` reste faible (< 0,36) : ces modèles
  détectent surtout le début de vie et manquent une grande partie des
  séquences de fin de vie ;
- le split `test` ne contient que deux spécimens (775 séquences corrélées) ;
  l'écart entre CNN 1D et GRU (0,6090 contre 0,5910 en accuracy, 0,7180 contre
  0,7874 en ROC-AUC) n'est pas significatif avec un seul seed ;
- par condition sur `test`, les ROC-AUC du CNN 1D varient d'environ 0,66 à
  0,75 pour les conditions bien représentées (et 0,0 pour `LW5000Int5000` qui
  ne compte que 2 séquences) ; ceux du GRU varient d'environ 0,77 à 0,88 pour
  les conditions bien représentées. Les conditions à très faible effectif ne
  permettent pas de conclusion ;
- la cible reste un proxy temporel dérivé des cycles enregistrés, pas une
  vérité terrain de défaillance ni une estimation de RUL.

### 5.3 Commandes et suivi

```powershell
python main.py sensors sequence plan
python main.py sensors sequence run --execute --no-mlflow --architecture cnn1d
python main.py sensors sequence run --execute --no-mlflow --architecture gru --name ae_phase_gru
```

Chaque exécution écrit le rapport dans `runs/sensors/sequence/<name>.json` et
un enregistrement de suivi de type `sensor_sequence` dans
`runs/sensors/experiments/<name>.json` (mêmes garanties JSON local / MLflow
optionnel que la baseline).

## 6. Suivi des expériences

Chaque exécution réelle (`--execute`) écrit un enregistrement JSON local dans
`sensors.tracking_dir` (par défaut `runs/sensors/experiments/`) en plus du
rapport de baseline ou de séquence. L'enregistrement contient les métriques
aplaties, le SHA-256 du rapport, le SHA-256 du manifeste de cache, les
paramètres, l'état Git et l'état MLflow.

MLflow est optionnel : renseigner `sensors.mlflow_tracking_uri`, `--mlflow-uri`
ou la variable `MLFLOW_TRACKING_URI`. Un nouvel envoi du même rapport met à
jour l'enregistrement local et reprend le run MLflow précédent s'il était
`logged`. En cas d'échec MLflow, le rapport et l'enregistrement local sont
conservés, l'erreur est consignée et la commande renvoie un code non nul.

Sur l'hôte de développement courant, le paquet `mlflow` n'est pas installé
(un dossier `mlflow/` de contexte Docker existe à la racine mais n'est pas le
paquet Python) : le suivi JSON local y reste la voie par défaut. L'envoi
MLflow a été validé réellement le 29/12/2026 contre le serveur MLflow Docker
actif (`http://mlflow:5000`, expérience `aerosense-sensors`, vérifié via
`POST /api/2.0/mlflow/runs/search` et `GET /api/2.0/mlflow/artifacts/list`) :

- baseline exécutée dans `prefect-worker` (`mlflow 2.17.0`,
  `scikit-learn 1.9.1`) : run `7f8c2c9b76304a9d9a22a7e5ceb57178`
  (`ae_phase_logreg_mlflow`), report
  `runs/sensors/baseline/ae_phase_logreg_mlflow.json`, métriques `test`
  accuracy 0,5595 / balanced accuracy 0,6035 / F1 `late` 0,4425 / ROC-AUC
  0,6337, artefact `sensor_report/ae_phase_logreg_mlflow.json` (9 552 octets) ;
  les écarts avec le rapport hôte de référence (accuracy 0,5591) proviennent
  de la version de `scikit-learn` (1.6.1 sur l'hôte, 1.9.1 dans le worker) ;
- suivi d'un rapport séquentiel réel existant (`runs/sensors/sequence/ae_phase_cnn1d.json`)
  rejoué via `log_sensor_experiment` : run
  `4be73e71d6364ae1b220cdb20553c2b4` (`ae_phase_cnn1d`, type
  `sensor_sequence`), métriques `test` identiques au rapport (accuracy 0,6090,
  ROC-AUC 0,7180), artefact `sensor_report/ae_phase_cnn1d.json` (13 584 octets).

Limite : l'entraînement CNN/GRU avec MLflow actif n'a pas été exécuté dans le
worker car son image n'installe pas `torch` ; seules la baseline (sklearn) et
la journalisation d'un rapport séquentiel réel ont été exécutées en conteneur.

## 7. Reproductibilité et vérifications

- Les rapports et le cache sont écrits sous `runs/sensors/` et
  `data/processed/sensors/`, ignorés par Git ; les sources sous `data/raw/` ne
  sont jamais modifiées.
- Tests dédiés : `tests/test_sensors.py` (15 tests) avec données synthétiques,
  fixtures MAT v5/v7.3 pour la sonde `Signals`, runner MATLAB simulé et
  entraînement PyTorch court sur CPU ; les tests de paramètres et CLI couvrent
  la section `sensors` et les commandes ajoutées.
- Commande de vérification ciblée : `python main.py tests run sensors`.
- Limite de reproductibilité : la conversion du cache AE dépend de MATLAB ; les
  très gros fichiers `Signals_*.mat` sont inventoriés et sondés sans payload
  (10/10 tables détectées) mais leur contenu n'est pas encore décodé, et la
  sonde v7.3 dépend de `h5py`.
