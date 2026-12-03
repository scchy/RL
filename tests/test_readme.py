import re
from pathlib import Path


def test_readme_local_links_exist_and_environment_cells_are_not_links():
    readme = Path(__file__).parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert "](state:" not in text

    targets = re.findall(r"!?\[[^]]*\]\(([^)]+)\)", text)
    assert targets
    missing = []
    for target in targets:
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        local_path = target.split("#", maxsplit=1)[0]
        if not (readme.parent / local_path).exists():
            missing.append(target)
    assert not missing, f"Missing README links: {missing}"
