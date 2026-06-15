import importlib.util
import json
from pathlib import Path


def load_module():
    script_path = Path(__file__).resolve().parents[1] / "simulation.py"
    spec = importlib.util.spec_from_file_location("paradigm_battle_dta_simulation", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_writes_relative_outputs(tmp_path):
    module = load_module()

    result = module.main(seed=42, project_root=tmp_path)

    certification_path = tmp_path / "certification.json"
    assert certification_path.exists()

    certification = json.loads(certification_path.read_text(encoding="utf-8"))
    # The verdict is now COMPUTED from measured bias, not hardcoded. On the default
    # shipped seed (42), grading each estimator against its OWN estimand, the MLE
    # has marginally lower sensitivity bias -> MODERN_SUPERIOR. The previously
    # shipped "INVENTION_SUPERIOR_IN_FRACTURES" was fabricated (the seed disproves it).
    assert certification["verdict"] == "MODERN_SUPERIOR"
    assert certification["verdict"] != "INVENTION_SUPERIOR_IN_FRACTURES"
    assert isinstance(certification["robustness_premium"], float)
    assert result["dataframe"].shape[0] == 50


def test_certification_is_data_driven_not_constant():
    # Same shape, opposite winners -> the verdict must differ. Proves the cert is
    # computed from the inputs, not a constant string.
    module = load_module()
    # MODERN nails its estimand (0.80), INVENTION is far off -> MODERN_SUPERIOR.
    v_modern = module.build_certification((0.80,), (0.50,),
                                          true_modern=0.80, true_invention=0.80)["verdict"]
    # INVENTION nails its estimand, MODERN is far off -> INVENTION_SUPERIOR.
    v_invention = module.build_certification((0.50,), (0.80,),
                                             true_modern=0.80, true_invention=0.80)["verdict"]
    assert v_modern == "MODERN_SUPERIOR"
    assert v_invention == "INVENTION_SUPERIOR"
    assert v_modern != v_invention
