import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CAT_COLS  = ['merch', 'cat_id', 'gender', 'one_city', 'us_state', 'post_code', 'jobs']
DROP_COLS = ['name_1', 'name_2', 'street']


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.debug('Adding time features...')
    df['transaction_time'] = pd.to_datetime(df['transaction_time'], errors='coerce')
    dt = df['transaction_time'].dt
    df['hour']       = dt.hour
    df['dayofweek']  = dt.dayofweek
    df['month']      = dt.month
    df['year']       = dt.year
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['is_night']   = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df.drop(columns='transaction_time', inplace=True)
    return df


def add_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.debug('Calculating distances...')
    df['distance_km'] = np.sqrt(
        (df['lat'] - df['merchant_lat']) ** 2 +
        (df['lon'] - df['merchant_lon']) ** 2
    ) * 111
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.debug('Adding amount features...')
    if 'amount' in df.columns:
        df['amount_log']     = np.log1p(df['amount'])
    if 'population_city' in df.columns:
        df['population_log'] = np.log1p(df['population_city'])
    if 'amount' in df.columns and 'population_city' in df.columns:
        df['amount_per_pop'] = df['amount'] / (df['population_city'] + 1)
    df.drop(columns=[c for c in ['amount', 'population_city'] if c in df.columns], inplace=True)
    return df


def load_train_data() -> pd.DataFrame:
    logger.info('Loading training data...')
    train = pd.read_csv('./train_data/train.csv')
    train.drop(columns=[c for c in DROP_COLS if c in train.columns], inplace=True)
    logger.info('Train data loaded. Shape: %s', train.shape)
    return train


def run_preproc(train: pd.DataFrame, input_df: pd.DataFrame) -> pd.DataFrame:
    logger.info('Starting preprocessing...')
    df = input_df.copy()

    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    df = add_time_features(df)
    logger.info('Time features added. Shape: %s', df.shape)

    df = add_distance_features(df)
    logger.info('Distance features added. Shape: %s', df.shape)

    df = add_amount_features(df)
    logger.info('Amount features added. Shape: %s', df.shape)

    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna('unknown')

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    logger.info('Preprocessing complete. Output shape: %s', df.shape)
    return df
