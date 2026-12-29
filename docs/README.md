# Documentation AeroSense_ML

Cette documentation complète le fichier [`ReadME`](../ReadME) à la racine du
dépôt, qui reste la référence de l'historique et des règles de développement.
Elle décrit uniquement des fonctionnalités et des résultats présents dans le
dépôt ou vérifiés localement ; les éléments non exécutés sont signalés comme
tels.

| Document | Contenu |
| --- | --- |
| [`installation.md`](installation.md) | Installation locale Windows, Docker de développement et surcouche de production, vérifications et dépannage |
| [`datasets_licences_protocole.md`](datasets_licences_protocole.md) | Datasets sources et préparés, licences connues, tables de métadonnées, protocole de séparation et d'évaluation |
| [`capteurs_donnees.md`](capteurs_donnees.md) | Volet capteurs (Phase 4 partielle) : sources AE/SHM, provenance et licences, cache MATLAB, sonde sélective des signaux, validation, fenêtrage, baseline temporelle, modèles séquentiels CNN 1D/GRU, suivi MLflow et limites |
| [`architecture.md`](architecture.md) | Composants, responsabilités, diagrammes d'architecture et de flux de données, stockage |
| [`scenario_demo.md`](scenario_demo.md) | Scénario de démonstration reproductible, résultats attendus et solutions de repli |
| [`rapport_scientifique.md`](rapport_scientifique.md) | Méthodologie, expériences vision, résultats mesurés, limites et perspectives |

## Règles de lecture

- Toutes les commandes sont données pour PowerShell depuis la racine du dépôt
  (`Aerosense_ML`), sauf indication contraire.
- Les chemins sont relatifs au dépôt ; aucun chemin propre à une machine n'est
  nécessaire.
- Les valeurs par défaut proviennent de [`params.yaml`](../params.yaml) et les
  résultats cités proviennent des artefacts présents sous `runs/vision/` et
  `runs/sensors/`.
- Les parties non encore livrées (tests d'intégration réels de bout en bout,
  mesures de performance complémentaires, slides de soutenance) sont listées
  dans la feuille de route du `ReadME` (Phase 10).

## Vérifications rapides

```powershell
python main.py params check
python main.py tests run-all
docker compose config --quiet
```

La configuration de production fusionnée se vérifie avec :

```powershell
docker compose --env-file .env.prod -f docker-compose.yml -f docker-compose.prod.yml config --quiet
```
