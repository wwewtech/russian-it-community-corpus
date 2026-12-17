"""Every committed probe report must have a reproduction script in the repository.

All probe drivers originally lived in the gitignored `logs/` directory, so the
measurements in `reports/eval_matrix_2026-12-16.json` could be read but not
re-run from a clean checkout. This guard keeps the tracked `scripts/probes/`
directory in sync with the committed reports.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBES_DIR = REPO_ROOT / "scripts" / "probes"
REPORTS = REPO_ROOT / "reports"


class TestProbeReproduction(unittest.TestCase):
    def test_probe_scripts_are_tracked(self) -> None:
        names = {p.name for p in PROBES_DIR.glob("*.py")}
        for required in (
            "probe_base_3b.py",
            "probe_3b_humaneval_ppl.py",
            "probe_3b_humaneval_cap.py",
            "probe_135m_lora_humaneval_cap.py",
            "probe_17b_lora_humaneval_cap.py",
            "run_humaneval17.py",
            "run_rummlu_any.py",
            "recompute_ppl_bpb.py",
            "probe_ppl_stripped.py",
            "ppl_recipe_2x2.py",
            "measure_placeholder_share.py",
        ):
            self.assertIn(required, names, f"missing reproduction script {required}")

    def test_probe_scripts_have_no_gitignored_logs_dependency(self) -> None:
        """Scripts must not require logs/ to run (logs/ is not in the repo)."""
        for path in PROBES_DIR.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            # usage lines point at scripts/probes now; only the recompute script
            # intentionally writes intermediate JSON to logs/ (documented).
            if path.name == "recompute_ppl_bpb.py":
                continue
            self.assertNotIn("python logs/", text, f"{path.name} still tells the user to run from logs/")

    def test_every_base_probe_report_has_its_script(self) -> None:
        matrix = json.loads((REPORTS / "eval_matrix_2026-12-16.json").read_text(encoding="utf-8"))
        for probe in matrix.get("base_probes", []):
            for key in ("rummlu", "humaneval"):
                report_name = probe["sources"][key]
                self.assertTrue((REPORTS / report_name).is_file(), report_name)
                self.assertTrue((REPORTS / report_name.replace(".json", ".jsonl")).is_file(), report_name)
        self.assertTrue((PROBES_DIR / "probe_base_3b.py").is_file())
        self.assertTrue((PROBES_DIR / "probe_3b_humaneval_ppl.py").is_file())


if __name__ == "__main__":
    unittest.main()
