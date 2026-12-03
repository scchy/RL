import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).parents[1]
MANIFEST_PATH = ROOT / "src" / "test" / "checkpoints.json"
REQUIRED_FIELDS = {
    "id",
    "environment",
    "algorithm",
    "entry",
    "gif",
    "seed",
    "network",
    "preprocessing",
    "status",
    "artifacts",
    "missing_reason",
}


def load_entries():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["entries"]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_manifest_covers_every_historical_result_exactly_once():
    entries = load_entries()
    ids = [entry["id"] for entry in entries]
    gifs = {entry["gif"] for entry in entries}
    results = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    result_gifs = {f"docs/{path}" for path in re.findall(r"!\[[^]]*\]\((pic/[^)]+)\)", results)}

    assert len(entries) == 23
    assert len(ids) == len(set(ids))
    assert gifs == result_gifs
    assert sum(entry["status"] == "available" for entry in entries) == 19
    assert {entry["id"] for entry in entries if entry["status"] == "missing"} == {
        "dueling-dqn-cartpole-v1",
        "dueling-dqn-mountaincar-v0",
        "dueling-dqn-acrobot-v1",
        "sac-reacher-v4",
    }


def test_manifest_metadata_and_experiment_entries_are_valid():
    for entry in load_entries():
        assert REQUIRED_FIELDS <= entry.keys(), entry["id"]
        assert isinstance(entry["network"], dict) and entry["network"], entry["id"]
        assert isinstance(entry["preprocessing"], dict) and entry["preprocessing"], entry["id"]
        assert entry["seed"] is None or isinstance(entry["seed"], int), entry["id"]
        assert (ROOT / entry["gif"]).is_file(), entry["id"]

        entry_file, function_name = entry["entry"].split("::", maxsplit=1)
        entry_path = ROOT / entry_file
        assert entry_path.is_file(), entry["id"]
        assert re.search(
            rf"^def {re.escape(function_name)}\(",
            entry_path.read_text(encoding="utf-8"),
            re.MULTILINE,
        ), entry["id"]

        if entry["status"] == "available":
            assert entry["artifacts"], entry["id"]
            assert entry["missing_reason"] is None, entry["id"]
        elif entry["status"] == "missing":
            assert entry["artifacts"] == [], entry["id"]
            assert entry["missing_reason"], entry["id"]
        else:
            raise AssertionError(f"Unknown checkpoint status for {entry['id']}: {entry['status']}")


def test_available_artifacts_exist_and_match_recorded_hashes():
    for entry in load_entries():
        for artifact in entry["artifacts"]:
            path = ROOT / artifact["path"]
            assert path.is_file(), f"{entry['id']}: {artifact['path']}"
            assert re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"]), entry["id"]
            assert file_sha256(path) == artifact["sha256"], entry["id"]
