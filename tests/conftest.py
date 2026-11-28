import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
warnings.filterwarnings("ignore", category=UserWarning)

from src import config  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    if not config.ORDER_DATASET.exists():
        pytest.skip("run `python run_pipeline.py` first")
    from src.feature_engineering import load_order_dataset
    return load_order_dataset()


@pytest.fixture(scope="session")
def full_dataset():
    if not config.ORDER_DATASET.exists():
        pytest.skip("run `python run_pipeline.py` first")
    from src.feature_engineering import load_order_dataset
    return load_order_dataset(eligible_only=False)


@pytest.fixture(scope="session")
def model():
    if not (config.MODELS_DIR / "opsmind_model.joblib").exists():
        pytest.skip("run `python run_pipeline.py` first")
    from src.train import load_model
    return load_model()
