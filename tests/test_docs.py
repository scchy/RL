import re
from pathlib import Path


DOCS_ROOT = Path(__file__).parents[1] / "docs"


def test_docsify_has_one_complete_configuration():
    index = (DOCS_ROOT / "index.html").read_text(encoding="utf-8")
    assert index.count("window.$docsify =") == 1
    assert 'lang="zh-CN"' in index
    assert "paths: 'auto'" in index
    assert (DOCS_ROOT / "assets" / "style.css").is_file()


def test_navigation_local_links_exist():
    navigation = ["README.md", "_coverpage.md", "_navbar.md", "_sidebar.md", "results.md"]
    missing = []
    for name in navigation:
        document = DOCS_ROOT / name
        text = document.read_text(encoding="utf-8")
        for target in re.findall(r"!?\[[^]]*\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            local_path = target.split("#", maxsplit=1)[0]
            if not (DOCS_ROOT / local_path).exists():
                missing.append(f"{name}: {target}")
    assert not missing, f"Missing documentation links: {missing}"
