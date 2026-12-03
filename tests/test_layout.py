from pathlib import Path


PROJECT_ROOT = Path(__file__).parents[1]


def test_repository_has_focused_product_and_experiment_areas():
    for directory in ("src", "examples", "tests", "docs", "projects", "experiments"):
        assert (PROJECT_ROOT / directory).is_dir()
    assert (PROJECT_ROOT / "experiments" / "train.ipynb").is_file()
    assert not (PROJECT_ROOT / "src" / "RLAlgo" / "test.py").exists()
    assert not (PROJECT_ROOT / "src" / "RLAlgo" / "test_svg.py").exists()


def test_legacy_experiment_paths_remain_available():
    for name in ("cs285_2023HW", "joyRLTask", "Self_Study"):
        compatibility_path = PROJECT_ROOT / name
        assert compatibility_path.is_symlink()
        assert compatibility_path.resolve().is_dir()
        assert compatibility_path.resolve().parent == PROJECT_ROOT / "experiments"
