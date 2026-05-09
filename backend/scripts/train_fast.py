"""Fast training: XGBoost only, all states. ~2-3 min total."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.data_loader import load_raw
from app.ml.preprocessing import preprocess
from app.ml.trainer import _factories, _cv_one_model
from app.ml import registry
from app.core.config import get_settings


def main():
    s = get_settings()
    df = load_raw()
    df = preprocess(df, freq=s.freq)
    factories = _factories()
    xgb_factory = factories["xgboost"]   # callable, not string

    print("\n" + "=" * 60)
    print(f"Fast training (XGBoost only) — {df['state'].nunique()} states")
    print("=" * 60)

    for i, (state, g) in enumerate(df.groupby("state"), 1):
        g = g.reset_index(drop=True)
        try:
            metrics = _cv_one_model(xgb_factory, g, horizon=8, n_splits=2)
            model = xgb_factory()
            model.fit(g)
            registry.save_model(state, model)
            registry.write_metrics(state, {"xgboost": metrics})
            registry.write_winner(state, "xgboost", metrics)
            registry.write_history(state, g)
            print(f"  [{i:2d}/43] {state:<22} MAPE={metrics['mape']:.2f}%")
        except Exception as e:
            print(f"  [{i:2d}/43] {state:<22} FAILED: {e}")

    print("=" * 60)
    print(f"Done. Artifacts at {s.artifacts_dir}")


if __name__ == "__main__":
    main()