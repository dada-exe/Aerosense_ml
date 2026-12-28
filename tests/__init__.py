"""Suite de tests unitaires AeroSense_ML (stdlib unittest)."""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Les commandes CLI instrumentées pendant les tests écrivent leurs métriques
# dans un dossier temporaire isolé, jamais dans le storage réel du dépôt.
os.environ["TASK_METRICS_DIR"] = str(
    Path(tempfile.gettempdir()) / f"aerosense_test_metrics_{os.getpid()}"
)
