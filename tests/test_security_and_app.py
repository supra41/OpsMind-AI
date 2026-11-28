import re
import runpy

import pytest

from src import config

ROOT = config.ROOT


def test_gitignore_excludes_data_and_secrets():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in ("data/raw/", ".env", ".venv", "data/processed/", "models/*.joblib"):
        assert entry in gi


def test_no_secrets_in_source():
    pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|gsk_[A-Za-z0-9]{20,})")
    for p in list(ROOT.glob("src/*.py")) + list(ROOT.glob("app/**/*.py")) + [ROOT / ".env.example"]:
        assert not pat.search(p.read_text(encoding="utf-8")), p


@pytest.mark.parametrize("page,inputs", [
    ("overview", {}), ("overview", {"Period": "valid", "Customer states": ["SP", "RJ"]}),
    ("order_analysis", {}), ("model_performance", {}),
    ("ai_assistant", {"chat_input": "Summarize the high-risk review queue"}),
])
def test_dashboard_pages_render(page, inputs):
    if not config.APP_DB.exists():
        pytest.skip("run the pipeline first")
    import st_stub
    st_stub.install(inputs)
    try:
        runpy.run_path(str(ROOT / "app" / "pages" / f"{page}.py"), run_name="__main__")
    except st_stub.StopPage:
        pass
