"""Training hooks."""
import json
from pathlib import Path

from detectron2.engine import hooks


class PersistentBestCheckpointer(hooks.BestCheckpointer):
    """BestCheckpointer whose best value survives a resume.

    Detectron2 keeps the best validation score only in memory, so after a
    resume the first evaluation would overwrite model_best.pth even if it is
    worse. The best score and iteration are stored in best_metric.json and
    reloaded at start-up."""

    def __init__(self, *a, state_file, **k):
        super().__init__(*a, **k)
        self._state_file = Path(state_file)
        if self._state_file.exists():
            s = json.loads(self._state_file.read_text())
            self.best_metric, self.best_iter = s["best_metric"], s["best_iter"]

    def _update_best(self, val, iteration):
        ok = super()._update_best(val, iteration)
        if ok is not False and self.best_iter == iteration:
            self._state_file.write_text(json.dumps(
                {"metric": self._val_metric, "best_metric": self.best_metric,
                 "best_iter": self.best_iter}, indent=2))
        return ok
