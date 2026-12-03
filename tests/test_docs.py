import re
from pathlib import Path


DOCS_ROOT = Path(__file__).parents[1] / "docs"


def test_vitepress_has_complete_configuration():
    config = (DOCS_ROOT / ".vitepress" / "config.mts").read_text(encoding="utf-8")
    assert "lang: 'zh-CN'" in config
    assert "base: '/RL/'" in config
    assert "provider: 'local'" in config
    assert "md.use(mathjax3)" in config
    for name in (
        "rl-route",
        "learning-timesteps",
        "offline-rl-decision",
        "agent-loop",
        "dqn-variants",
        "ppo-clip",
        "sac-entropy",
    ):
        assert (DOCS_ROOT / "public" / "diagrams" / f"{name}.svg").is_file()
        assert (DOCS_ROOT / "diagrams" / f"{name}.json").is_file()
    assert (DOCS_ROOT / "public" / "logo.svg").is_file()
    assert (DOCS_ROOT / ".vitepress" / "theme" / "index.ts").is_file()


def test_vitepress_navigation_targets_exist():
    config = (DOCS_ROOT / ".vitepress" / "config.mts").read_text(encoding="utf-8")
    missing = []
    for target in re.findall(r"link: '(/[^']*)'", config):
        relative_path = "index.md" if target == "/" else f"{target.lstrip('/')}.md"
        if not (DOCS_ROOT / relative_path).is_file():
            missing.append(target)
    assert not missing, f"Missing VitePress navigation targets: {missing}"


def test_navigation_local_links_exist():
    navigation = ["index.md", "quickstart.md", "guide.md", "results.md"]
    missing = []
    for name in navigation:
        document = DOCS_ROOT / name
        text = document.read_text(encoding="utf-8")
        for target in re.findall(r"!?\[[^]]*\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            local_path = target.split("#", maxsplit=1)[0]
            if local_path.startswith("/"):
                candidate = DOCS_ROOT / "public" / local_path.lstrip("/")
            else:
                candidate = document.parent / local_path
            if not candidate.exists():
                missing.append(f"{name}: {target}")
    assert not missing, f"Missing documentation links: {missing}"
