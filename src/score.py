import logging

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

logger = logging.getLogger(__name__)


def score(df: pd.DataFrame, model_path: str) -> tuple[np.ndarray, CatBoostClassifier]:
    logger.info(f"Loading model from {model_path}")
    model = CatBoostClassifier()
    model.load_model(model_path)

    logger.info("Scoring dataset...")
    predictions = model.predict_proba(df)[:, 1]
    logger.info(f"Scoring done. {len(predictions)} predictions generated.")
    return predictions, model
