# Fraud Detection Service — MLOps HW1

Сервис инференса модели детекции фрода по транзакциям (соревнование teta-ml-1-2025).  
Принимает `test.csv` из монтированной папки `./input`, выгружает результаты в `./output`. Выполнен в обучающих целях на курсе ШАД МТС 2025-2026.
Севостьянова Александра 

## Структура проекта

```
.
├── app/
│   └── app.py
├── src/
│   ├── preprocessing.py
│   └── scorer.py
├── models/
│   └── catboost_model.cbm
├── notebooks/
│   └── fraud_detection.ipynb
├── input/
├── output/
├── Dockerfile
└── requirements.txt
```

## Как работает сервис

1. Контейнер стартует и проверяет наличие `*.csv` в `/app/input`
2. При обнаружении файла запускает pipeline:
   - `preprocessing.py` — временные признаки, расстояние до продавца, log-трансформации суммы и населения, заполнение пропусков
   - `scorer.py` — загрузка модели CatBoost, predict_proba
3. Продолжает следить за папкой для новых файлов (через `watchdog`)

## Модель

CatBoost классификатор, обученный на датасете транзакций.
Инференс только на CPU. Предсказывает вероятность фрода (float 0-1).

**Ключевые признаки** (по важности): `amount_log`, `cat_id`, `hour`, `is_night`, `merch`.

## Выходные файлы

| Файл | Описание |
|---|---|
| `sample_submission.csv` | предсказания модели (`index`, `prediction`) |
| `feature_importances.json` | топ-5 важных признаков (`feature: importance`) |
| `score_distribution.png` | график распределения предсказанных скоров |

## Сборка и запуск - пошаговое руководство

1. Скачать файл `train.csv` из соревнования https://www.kaggle.com/competitions/teta-ml-1-2025 и разместить в директории `./train_data`

2. Собрать Docker image

```bash
docker build -t fraud-detector .
```

3. Запустить контейнер

```bash
docker run --rm `
  -v ${PWD}/input:/app/input `
  -v ${PWD}/output:/app/output `
  fraud-detector
```

4. После запуска сервиса (появления в логах сообщения: [INFO] Watching /app/input for new files...) можно приступать к скорингу данных:

5. Разместить файл формата test.csv из соревнования https://www.kaggle.com/competitions/teta-ml-1-2025 в директории ./input

6. Начнется препроцессинг и скоринг данных, по его окончании файлы будут записаны, а в логе отобразится информация о завершении: 

```bash
[INFO] Saved submission: /app/output/sample_submission.csv
[INFO] Saved feature importances: /app/output/feature_importances.json
[INFO] Saved score distribution: /app/output/score_distribution.png
```

7. Забрать результаты

Забрать результаты из папки `output/`:

```
output/
├── sample_submission.csv
├── feature_importances.json
└── score_distribution.png
```

