import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "validate" / "validate_dataset.py"
SPEC = importlib.util.spec_from_file_location("validate_dataset", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def record(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "id": "tr_1",
        "language": "tr",
        "domain": "hotel",
        "user_message": "Ek havlu gönderebilir misiniz?",
        "intent": "extra_towel_request",
        "entities": {"item": "towel"},
        "department": "housekeeping",
        "action": "create_service_request",
        "information_dependency": "domain",
        "contains_pii": False,
        "allowed_for_training": False,
        "scenario_group": "towel_01",
        "source": "synthetic_evren",
        "reviewed": False,
        "split": "train",
    }
    result.update(overrides)
    return result


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def test_valid_main_dataset_passes(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "main.jsonl", [record()])
    assert MODULE.check_dataset(path) == []


def test_valid_hard_negative_passes(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "hard.jsonl", [record(
        id="hn_1",
        intent="room_cleaning_request",
        split="hard_negative_eval",
        contrast_target_intent="extra_towel_request",
    )])
    assert MODULE.check_dataset(path, hard_negatives=True) == []


def test_training_enabled_pii_and_unknown_intent_fail(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "bad.jsonl", [record(
        allowed_for_training=True,
        contains_pii=True,
        intent="unknown_intent",
    )])
    errors = MODULE.check_dataset(path)
    assert any("must not be allowed for training" in error for error in errors)
    assert any("flagged as PII" in error for error in errors)
    assert any("unknown intent" in error for error in errors)


def test_duplicate_and_split_leakage_fail(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "leak.jsonl", [
        record(),
        record(id="tr_2", user_message="Ek havlu gönderebilir misiniz?", split="test"),
    ])
    errors = MODULE.check_dataset(path)
    assert any("duplicate message" in error for error in errors)
    assert any("leaks across splits" in error for error in errors)


def test_hard_negative_target_must_differ(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "bad-hard.jsonl", [record(
        split="hard_negative_eval",
        contrast_target_intent="extra_towel_request",
    )])
    errors = MODULE.check_dataset(path, hard_negatives=True)
    assert any("must differ" in error for error in errors)


def test_invalid_json_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    assert any("invalid JSON" in error for error in MODULE.check_dataset(path))


def test_malformed_label_types_are_reported_without_crashing(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "wrong-types.jsonl", [record(intent=["not", "a", "string"], language={"tr": True})])
    errors = MODULE.check_dataset(path)
    assert any("unknown intent" in error for error in errors)
    assert any("unsupported language" in error for error in errors)
