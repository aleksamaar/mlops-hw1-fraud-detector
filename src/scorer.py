import logging

import pandas as pd
from catboost import CatBoostClassifier

logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')
model = CatBoostClassifier()
model.load_model('./models/catboost_model.cbm')
logger.info('Pretrained model imported successfully.')


def make_pred(dt: pd.DataFrame, path_to_file: str) -> pd.DataFrame:
    submission = pd.DataFrame({
        'index':      pd.read_csv(path_to_file).index,
        'prediction': model.predict_proba(dt)[:, 1],
    })
    logger.info('Prediction complete for file: %s', path_to_file)
    return submission
