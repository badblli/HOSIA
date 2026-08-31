import importlib.util
from pathlib import Path


def test_ontology_validator_passes() -> None:
    root = Path(__file__).resolve().parents[1]
    module_path = root / "scripts" / "validate" / "validate_ontology.py"
    spec = importlib.util.spec_from_file_location("validate_ontology", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
