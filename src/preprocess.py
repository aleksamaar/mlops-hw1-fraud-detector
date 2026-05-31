import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CAT_COLS  = ['merch', 'cat_id', 'gender', 'one_city', 'us_state', 'post_code', 'jobs']
DROP_COLS = ['name_1', 'name_2', 'street']


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Starting preprocessing...")
    df = df.copy()

    if 'transaction_time' in df.columns:
        dt = pd.to_datetime(df['transaction_time'], errors='coerce')
        df['hour']       = dt.dt.hour
        df['dayofweek']  = dt.dt.dayofweek
        df['month']      = dt.dt.month
        df['year']       = dt.dt.year
        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        df['is_night']   = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
        df.drop('transaction_time', axis=1, inplace=True)

    if 'lat' in df.columns and 'merchant_lat' in df.columns:
        df['distance_km'] = np.sqrt(
            (df['lat'] - df['merchant_lat']) ** 2 +
            (df['lon'] - df['merchant_lon']) ** 2
        ) * 111

    df.drop([c for c in DROP_COLS if c in df.columns], axis=1, inplace=True)

    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna('unknown')

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    logger.info(f"Preprocessing done. Shape: {df.shape}, columns: {df.columns.tolist()}")
    return df
