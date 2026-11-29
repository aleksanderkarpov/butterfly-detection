# Модели и оценка

Все команды выполняются из корня репозитория. Итоговая конфигурация — **OWLv2 base, порог 0,45**, F1@IoU 0,5 = 0,856 на 400 фото командного набора, посылка в Контест — 10/10.

## Окружение

Нужен Python 3.12. Веса моделей скачиваются отдельно, фотографии восстанавливаются по URL и SHA256 из манифестов:

```bash
python3 scripts/restore_images.py --dataset all
python3.12 -m venv .venv-models
.venv-models/bin/python -m pip install -r models/requirements.txt
.venv-models/bin/python -m pip install -r models/requirements-mlx.txt   # только Apple Silicon, для Qwen 4-bit
```

`models/requirements.lock.txt` — точные версии исходной среды (Apple M4, 16 ГБ, MPS). Её используйте, чтобы повторить результаты один в один.

## Модели и настройки

| Модель | Запрос | Порог | Прочее |
| --- | --- | --- | --- |
| `IDEA-Research/grounding-dino-tiny` | `a butterfly. a moth.` | box 0,25, text 0,25 | NMS 0,5, float32 |
| `google/owlv2-base-patch16-ensemble` | `a photo of a butterfly`, `a photo of a moth` | score 0,10 | NMS 0,5, float32 |
| `mlx-community/Qwen3-VL-2B-Instruct-4bit` | инструкция найти всех взрослых бабочек и вернуть JSON `bbox_2d` в шкале 0–1000 | — | greedy, до 512 токенов |

Перед процессором модели длинная сторона изображения уменьшается до 768 px с учётом EXIF. Qwen запускается в 4-битной версии MLX: bfloat16 не поместилась в память MPS. Точные запросы, версии весов и библиотек лежат в `config.json` каждого запуска.

## Запуск

```bash
.venv-models/bin/python -m models.download dino owlv2
.venv-models/bin/python -m models.run_all --manifest data/main_manifest.csv --output models/runs/reproduction_baseline --device mps --qwen-backend mlx
```

На Linux с NVIDIA: `models.download dino owlv2 qwen` и `--device cuda --qwen-backend torch`. Одну модель можно запустить через `models.run --model dino|owlv2|qwen`. Быстрая проверка на трёх фото: `--manifest models/smoke_manifest_portable.csv`.

Модели запускаются последовательно. Ошибка обработки сохраняется в поле `error` и не подменяется пустым списком рамок.

В каталоге каждого запуска:

- `predictions.jsonl` — рамки в формате Контеста;
- `config.json` — параметры, версии, хеши кода и манифеста;
- `raw_results.jsonl` — все кандидаты модели и время на каждое фото (в архиве релиза).

## Эксперименты с порогом

Пороговые варианты пересчитываются из сохранённых кандидатов базового запуска без повторного inference. Для этого нужны `raw_results.jsonl` из релиза.

```bash
.venv-models/bin/python -m models.threshold_experiment --baseline models/runs/baseline/dino --output models/runs/new_dino_035 --threshold 0.35
.venv-models/bin/python -m models.threshold_experiment --baseline models/runs/baseline/owlv2 --output models/runs/new_owlv2_045 --threshold 0.45
```

1. **DINO 0,25 → 0,35** (запланирован заранее): FP 217 → 96, FN 60 → 115, F1 0,678 → 0,691.
2. **OWLv2 0,10 → 0,45** (после первой посылки на 8/10): FP 327 → 39, FN 15 → 59, F1 0,663 → 0,856. Соседние пороги 0,40 и 0,50 дают 0,855 и 0,853, 5-fold CV — 0,850. Подробности — в [threshold_robustness.json](experiments/diagnostic_20261119/threshold_robustness.json).

Порог подобран на том же наборе, на котором считается F1, поэтому это оценка на знакомых данных, а не независимый тест.

## Сравнение и выбор

```bash
.venv-models/bin/python -m models.compare --runs models/runs/baseline/dino models/runs/baseline/owlv2 models/runs/baseline/qwen models/runs/dino_threshold_035 models/runs/owlv2_threshold_045_20261119 --gold crowd/results/annotations.jsonl --gold-provenance crowd/results/final_with_provenance.json --audit-report crowd/results/audit_queue.json --audit-events crowd/results/audit_events.json --manifest data/main_manifest.csv --group-column source_taxon_group --output models/new_selection.json
```

Метрики: внутри каждого фото рамки сопоставляются один к одному (максимальное паросочетание) при IoU ≥ 0,5 и ≥ 0,75. TP, FP и FN суммируются по всем фото, `F1 = 2TP / (2TP + FP + FN)`. Отдельно считаются ложные рамки на пустых кадрах и метрики по группам `source_taxon_group`. Побеждает лучший F1@0,5, при равенстве — более быстрая модель.

Результат сравнения — [selection_improved_20261119.json](selection_improved_20261119.json). Первое сравнение, по которому была отправлена посылка DINO 0,35 на 8/10, сохранено в [selection.json](selection.json).

## Экзаменационные предсказания

```bash
.venv-models/bin/python -m models.download owlv2 --revision cfd3195ba4ea9592eec887ded089f4c08eff231d --cache-dir models/cache
.venv-models/bin/python -m models.run_frozen --selection models/selection_improved_20261119.json --manifest data/exam/manifest.csv --output models/runs/reproduction_exam --cache-dir models/cache --offline
.venv-models/bin/python -m models.validate models/runs/reproduction_exam/predictions.jsonl --manifest data/exam/manifest.csv
```

`run_frozen` берёт все настройки из файла выбора и проверяет версии пакетов и код. Рамки вручную не правятся. Отправленные файлы:

- `runs/exam_owlv2_045_20261119/predictions.jsonl` — OWLv2 0,45, 10/10;
- `runs/exam_selected/predictions.jsonl` — DINO 0,35, 8/10.

## Источники

- [Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- [OWLv2 base](https://huggingface.co/google/owlv2-base-patch16-ensemble)
- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) и [MLX 4-bit версия](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit)
