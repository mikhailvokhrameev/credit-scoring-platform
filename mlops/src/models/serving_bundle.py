"""Prepare the runtime objects required by a serving model."""
import json
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from src.evaluation.explainer import ModelExplainer


def prepare_serving_bundle(bundle_dir, metadata):
    wrapper = joblib.load(bundle_dir / 'model.joblib')
    builder = joblib.load(bundle_dir / 'feature_builder.joblib')
    schema = json.loads((bundle_dir / 'schema.json').read_text())
    background = pd.read_parquet(bundle_dir / 'shap_background.parquet')
    temporary = tempfile.TemporaryDirectory(prefix='serving-shap-')
    try:
        explainer = ModelExplainer(
            wrapper, background, seed=metadata['provenance']['config']['seed'],
            max_background_samples=len(background), output_dir=Path(temporary.name),
        )
        return wrapper, builder, schema, explainer, temporary
    except Exception:
        temporary.cleanup()
        raise
