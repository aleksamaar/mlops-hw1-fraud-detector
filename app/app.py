import json
import logging
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from watchdog.events import FileSystemEventHandler
from watchdog.observers.polling import PollingObserver

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_train_data, run_preproc
from src.scorer import make_pred, model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('/app/logs/service.log'),
    ],
)
logger = logging.getLogger(__name__)

INPUT_DIR  = '/app/input'
OUTPUT_DIR = '/app/output'


class ProcessingService:
    def __init__(self):
        self.train = load_train_data()

    def process_single_file(self, path_to_file: str) -> None:
        logger.info('Processing file: %s', path_to_file)
        try:
            input_df = pd.read_csv(path_to_file)
            processed = run_preproc(self.train, input_df)
            submission = make_pred(processed, path_to_file)

            os.makedirs(OUTPUT_DIR, exist_ok=True)
            sub_path = os.path.join(OUTPUT_DIR, 'sample_submission.csv')
            submission.to_csv(sub_path, index=False)
            logger.info('Saved submission: %s', sub_path)

            fi = pd.Series(
                model.get_feature_importance(),
                index=processed.columns,
            ).sort_values(ascending=False)
            top5 = {k: round(float(v), 4) for k, v in fi.head(5).items()}
            fi_path = os.path.join(OUTPUT_DIR, 'feature_importances.json')
            with open(fi_path, 'w') as f:
                json.dump(top5, f, indent=2)
            logger.info('Saved feature importances: %s', fi_path)

            scores = submission['prediction'].values
            fig, ax = plt.subplots(figsize=(10, 5))
            x = np.linspace(0, 1, 500)
            kde = gaussian_kde(scores)
            ax.plot(x, kde(x), color='steelblue', linewidth=2)
            ax.fill_between(x, kde(x), alpha=0.3, color='steelblue')
            ax.set_xlabel('Predicted Fraud Probability')
            ax.set_ylabel('Density')
            ax.set_title('Score Density Distribution')
            ax.grid(axis='y', alpha=0.3)
            ax.axvline(np.median(scores), color='red', linestyle='--', linewidth=1.5,
                       label=f'Median: {np.median(scores):.3f}')
            ax.legend()
            plt.tight_layout()
            plot_path = os.path.join(OUTPUT_DIR, 'score_distribution.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info('Saved score distribution: %s', plot_path)

        except Exception as e:
            logger.error('Failed to process %s: %s', path_to_file, e, exc_info=True)


class FileHandler(FileSystemEventHandler):
    def __init__(self, service: ProcessingService):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith('.csv'):
            logger.info('New file detected: %s', event.src_path)
            self.service.process_single_file(event.src_path)


if __name__ == '__main__':
    logger.info('Fraud Detection Service starting...')

    service = ProcessingService()

    for fname in os.listdir(INPUT_DIR):
        if fname.endswith('.csv'):
            service.process_single_file(os.path.join(INPUT_DIR, fname))

    observer = PollingObserver()
    observer.schedule(FileHandler(service), INPUT_DIR, recursive=False)
    observer.start()
    logger.info('Watching %s for new files...', INPUT_DIR)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
