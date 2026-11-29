# Локальные модели и оценка ДЗ5

Команды выполняются из корня репозитория. Окружение `.venv-models` изолировано от остальных Python-проектов. `models/requirements.lock.txt` фиксирует фактически установленные версии.

Текущий выбранный вариант — **OWLv2 score 0.45**, локальный F1@IoU0.5 **0.856305**. Автоматический exam завершён и принят Контестом **19 ноября в 11:10 МСК на 10/10**, OK, «Полное решение»: [submission_state.json](../submission_state.json). Это балл задачи Контеста, не итоговая оценка проекта. Исходный DINO 0.35 и первая посылка 8/10 сохраняются как история; слайды, репозиторий и защита остаются отдельными этапами.

## Установка и запуск

Нужен Python 3.12. Окружение и веса моделей в репозиторий не входят. В `data/images/` лежат 57 main-фотографий, нужных для проверки происхождения разметки; остальные фотографии восстанавливаются командой `python3 scripts/restore_images.py --dataset all` по сохранённым URL и SHA256. Установите Python 3.12 для своей ОС, затем:

```bash
python3.12 -m venv .venv-models
.venv-models/bin/python -m pip install -r models/requirements.txt
```

На Apple Silicon для разрешённого локального 4-битного Qwen установите отдельный набор:

```bash
.venv-models/bin/python -m pip install -r models/requirements-mlx.txt
```

В файле MLX зависимости ограничены Darwin/arm64. Linux/CUDA использует базовый `models/requirements.txt` и официальные веса Hugging Face, без MLX. При необходимости установите совместимую CUDA-сборку PyTorch из официального индекса PyTorch. Локальный `models/requirements.lock.txt` фиксирует окружение Mac и не предназначен для установки без изменений на Linux.

Для точного продолжения сохранённого сравнения на совместимом Apple Silicon после создания Python 3.12 venv установите `pip install -r models/requirements.lock.txt` через `.venv-models/bin/python -m pip`. `run_frozen` проверяет версии пакетов выбранного запуска; свежая установка по диапазонам версий может отличаться от них.

Apple Silicon:

```bash
.venv-models/bin/python -m models.download dino owlv2
.venv-models/bin/python -m models.run_all --manifest data/main_manifest.csv --output models/runs/baseline --device mps --qwen-backend mlx
```

MLX runner сам скачивает 4-битный checkpoint в общий локальный cache. Для Linux с NVIDIA:

```bash
.venv-models/bin/python -m models.download dino owlv2 qwen
.venv-models/bin/python -m models.run_all --manifest data/main_manifest.csv --output models/runs/baseline_cuda --device cuda --qwen-backend torch
```

`run_all` создаёт отдельный процесс для каждой модели и дожидается его завершения. `run` дополнительно берёт файловую блокировку, чтобы два новых запуска не загружали модели одновременно. На Linux с NVIDIA используйте `--device cuda`, на машине без ускорителя — `--device cpu`. На macOS ограничение sandbox может скрывать Metal; в этом случае требуется разрешённый локальный запуск с доступом к GPU. Переход на CPU автоматически при явно выбранном MPS не производится.

Если репозиторий уже содержит завершённый `models/runs/baseline`, для самостоятельного повторения задайте новый каталог, например `--output models/runs/reproduction_baseline`. Сохранённые результаты автоматически не перезаписываются. Параметр `--resume` предназначен для продолжения исходного запуска на той же машине с теми же путями, manifest, кодом, версиями и настройками.

Для одной модели и пробных трёх изображений:

```bash
.venv-models/bin/python -m models.run --model dino --manifest models/smoke_manifest_portable.csv --output models/runs/smoke/dino --device mps
```

Имена моделей: `dino`, `owlv2`, `qwen`. Доступны `--threshold`, `--text-threshold`, `--nms-threshold`, `--prompt`, `--max-side`, `--max-new-tokens`, `--revision`, `--dtype`, `--offline`, `--limit`, `--offset`. Для MLX одной модели используйте `--model qwen --backend mlx`, без `--device` и `--dtype`. Все параметры сохраняются. `--resume` допускается только с тем же manifest, кодом, checkpoint, версиями пакетов и конфигурацией; ошибки не превращаются в успех и автоматически не пропускаются при оценке.

Если ID и ожидаемые SHA256 уже окончательно зафиксированы, но скачивание ещё продолжается, `--available-only` обрабатывает только существующие файлы. Остальные ID сохраняются в `pending_download_ids`, без фальшивых ошибок модели. Такой частичный прогон завершается с кодом 2 и дополняется повторным запуском с `--resume`. До получения всех ID его нельзя оценивать или сдавать.

Manifest — CSV с целочисленным `photo_id` или `image_id`, `local_path`, необязательным `sha256` и реальными группами. Относительный `local_path` разрешается от каталога manifest; путь с префиксом `data/` — от родительского каталога `data`. Для переносимых экспериментов сохраняйте окончательный manifest до первого запуска. `models/smoke_manifest_portable.csv` содержит относительные пути к трём реальным фотографиям для переносимой технической проверки.

Каждый каталог запуска содержит:

- `predictions.jsonl`: только `photo_id`, нормированные `boxes` в формате left/top/width/height, `error`;
- `raw_results.jsonl`: исходные кандидаты или полный текст Qwen, фактические размеры изображения и входного тензора, SHA256, время и ошибки;
- `config.json`: prompt, пороги, точная версия checkpoint, версии библиотек, SHA256 кода/manifest и время загрузки;
- `summary.json` (создаётся при запуске): полнота прогона и число ошибок. При ошибке загрузки — `load_failure.json`.

Пустой список рамок означает успешное отсутствие детекций только при `error: null`. Ошибка разбора Qwen или обрезанный ответ сохраняются как ошибка. Модель не исправляет свой ответ повторными вызовами. Предобработка учитывает EXIF и сохраняет пропорции изображения; точные исходные, ориентированные и уменьшенные размеры записываются для каждой фотографии. Нормированные координаты относятся к ориентированному изображению, которое отображается в обычном браузере.

## Зафиксированный baseline

| Модель | Настройки |
|---|---|
| GroundingDINO tiny | `a butterfly. a moth.`, score 0.25, text 0.25, NMS 0.50, float32 |
| OWLv2 base | `a photo of a butterfly`, `a photo of a moth`, score 0.10, NMS 0.50, float32 |
| Qwen3-VL-2B-Instruct | Все взрослые дневные и ночные бабочки; исключить яйца/гусениц/куколок/других насекомых; JSON bbox_2d 0…1000; greedy decoding, max_new_tokens 512; MLX 4-bit на Apple Silicon |

Перед нативным processor каждого checkpoint длинная сторона ограничена 768 px. OWLv2 затем использует своё штатное изменение размера. Модели не обучаются, платные API не используются. На Mac 16 GiB первоначальный Qwen bfloat16 достиг лимита MPS; до основного сравнения выбран разрешённый 4-битный checkpoint `mlx-community/Qwen3-VL-2B-Instruct-4bit`, сконвертированный из официального Qwen. MLX ограничен 6 GiB памяти и 512 MiB cache, модели выполняются последовательно. Ни `trust_remote_code`, ни пользовательские скрипты модели не включаются. Вариант Torch/CUDA остаётся доступным, но его результаты считаются отдельным запуском. Parser допускает необязательную строку `label` рядом с `bbox_2d`; координаты из ответа не исправляются.

Первоначально запланированный пороговый эксперимент меняет только DINO score 0.25 → 0.35. Гипотеза: меньше ложных срабатываний, особенно на пустых фотографиях, при возможном снижении recall. Улучшение F1 заранее не предполагалось. Сохранённые кандидаты повторно фильтруются с неизменным NMS, поэтому второй inference не нужен. Его runtime явно обозначен как время постобработки, отдельно от общего времени исходного inference.

```bash
.venv-models/bin/python -m models.threshold_experiment --baseline models/runs/baseline/dino --output models/runs/dino_threshold_035 --threshold 0.35
```

## Дополнительный поиск порога 19 ноября

После первой посылки DINO 0.35 с баллом 8/10 команда решила улучшить результат. По сохранённым кандидатам на всех 400 main-фото выполнен новый исследовательский поиск порога; это дополнение после знакомства с эталоном, не первоначально зарегистрированный эксперимент. Экзаменационные изображения и предсказания диагностический скрипт не читал; скрытые метки не использовались. Исходный gold сохранён, включая спорные случаи и раскрытые ассистентские решения.

Новая конфигурация — **OWLv2 score 0.45**, прежние запросы `a photo of a butterfly` и `a photo of a moth`, NMS 0.50, 768 px, float32/MPS. От baseline OWLv2 0.10 отличается только порог; модель не обучалась, кандидаты до NMS повторно фильтруются без нового main-inference. Checkpoint `cfd3195ba4ea9592eec887ded089f4c08eff231d` и остальные параметры сохранены в [selection_improved_20261119.json](selection_improved_20261119.json).

| OWLv2 | TP / FP / FN при IoU 0.5 | F1@0.5 | Precision | Recall | F1@0.75 | Пустых кадров с FP |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline 0.10 | 336 / 327 / 15 | 0.662722 | 0.506787 | 0.957265 | 0.493097 | 76/111 |
| Новый порог 0.45 | 292 / 39 / 59 | 0.856305 | 0.882175 | 0.831909 | 0.653959 | 32/111 |

[Диагностика](experiments/diagnostic_20261119/threshold_robustness.json) проверила 11 порогов OWLv2 от 0.10 до 0.60 с шагом 0.05 и 9 порогов DINO. Соседние OWLv2 0.40/0.45/0.50 дают F1 0.854725/0.856305/0.852853. Внутренняя стратифицированная 5-fold CV выбирает порог на остальных четырёх частях: объединённый out-of-fold F1 для OWLv2 равен 0.850440, для DINO — 0.720839. Это диагностика после просмотра всего main, без группировки похожих сцен и авторов; независимым тестом она не является. Парный bootstrap из 2000 повторов даёт условный 95%-интервал разницы F1 OWLv2 0.45 минус DINO 0.35 `[0.112324, 0.225503]`. Он не учитывает неопределённость меток, зависимость сцен и выбор модели/порога, поэтому не предсказывает балл Контеста.

Команды ниже воспроизводят новые артефакты **в отдельной копии проекта с ещё не созданными выходами**; текущие результаты и первую посылку не перезаписывать. Пересчёт порога использует сырые выходы `raw_results.jsonl` из релиза (см. корневой README):

```bash
.venv-models/bin/python -m models.threshold_experiment --baseline models/runs/baseline/owlv2 --output models/runs/owlv2_threshold_045_20261119 --threshold 0.45
.venv-models/bin/python -m models.compare --runs models/runs/baseline/dino models/runs/baseline/owlv2 models/runs/baseline/qwen models/runs/dino_threshold_035 models/runs/owlv2_threshold_045_20261119 --gold crowd/results/annotations.jsonl --gold-provenance crowd/results/final_with_provenance.json --audit-report crowd/results/audit_queue.json --audit-events crowd/results/audit_events.json --manifest data/main_manifest.csv --group-column source_taxon_group --output models/selection_improved_20261119.json
.venv-models/bin/python -m models.run_frozen --selection models/selection_improved_20261119.json --manifest data/exam/manifest.csv --output models/runs/exam_owlv2_045_20261119 --cache-dir models/cache --offline
.venv-models/bin/python -m models.validate models/runs/exam_owlv2_045_20261119/predictions.jsonl --manifest data/exam/manifest.csv
```

Саму внутреннюю диагностику воспроизводит `.venv-models/bin/python models/experiments/diagnostic_20261119/threshold_robustness.py`; она записывает отчёт по фиксированному пути, поэтому её также запускать в отдельной копии. Это постобработка сохранённых кандидатов, без GPU и без exam.

Exam OWLv2 в `models/runs/exam_owlv2_045_20261119` завершён: **400 ID, 0 ошибок, 41 312 байт**. [frozen_selection.json](runs/exam_owlv2_045_20261119/frozen_selection.json) связывает файл с новым выбором: SHA256 selection `44f11e8984a5f4782f32541375d6881e89e460da578ca2ff81ff0004734ea08e`, SHA256 predictions `26175385458a6336e2cbd673f9768df85b05b3ea94b569d68e62ebcb9e6d9ef6`. Посылка UUID `1000006a-feae-e8c2-fc1d-9ebbc93d4f2f` принята **19 ноября в 11:10 МСК: 10/10, OK, «Полное решение»**; числовой ID при наблюдении не был получен. Исторические [selection.json](selection.json) и `models/runs/exam_selected/` сохраняют DINO и первую посылку 8/10. Подтверждение обеих отправок — [submission_state.json](../submission_state.json). Полный балл Контеста не означает F1=1 и не заменяет защиту проекта.

## Метрики и валидация

Командный gold должен покрывать все 400 изображений в том же формате JSONL и иметь проверяемое, честно раскрытое происхождение. Итоговый export — `crowd/results/annotations.jsonl`. В текущем эталоне 343 финальные версии имеют два независимых человеческих review, одна подтверждена отдельным человеком, 56 завершены явно раскрытым ассистентским разбором; они не объявляются независимой человеческой проверкой. Без готового полного gold метрики не создаются, а официальный выбор дополнительно требует проверки подробного provenance и аудита.

```bash
.venv-models/bin/python -m models.metrics --predictions models/runs/baseline/dino/predictions.jsonl --gold crowd/results/annotations.jsonl --raw models/runs/baseline/dino/raw_results.jsonl --output models/runs/baseline/dino/metrics.json
.venv-models/bin/python -m models.validate models/runs/baseline/dino/predictions.jsonl --manifest data/main_manifest.csv
.venv-models/bin/python -m pytest tests/test_metrics_models.py tests/test_metrics_portability.py -q
```

Оценка: независимое максимальное по мощности двудольное сопоставление при IoU ≥ 0.50 и ≥ 0.75, микро precision/recall/F1, число ошибок, число лишних рамок на пустых изображениях и доля пустых изображений с ложными рамками. Ошибочные изображения остаются в оценке: их реальные объекты считаются пропущенными. Неопределённые precision/recall/F1 при нулевом знаменателе обозначаются нулём и явно документируются. Группировка задаётся `--manifest ... --group-column source_taxon_group`; группы не выводятся из предсказаний модели.

Валидатор требует ровно 400 ожидаемых ID, отсутствие дублей ID и JSON-ключей, конечные координаты внутри изображения, положительные размеры рамок, размер файла не более 5 MiB и отсутствие ошибок. Для smoke используйте `--expected-count 3`. Контестная проверка выполняется по `data/exam/manifest.csv`, а не по командной обучающей выборке. Успешная проверка формата не подтверждает качество и не означает отправку файла в контест.

После завершения разметки и разрешения споров с подтверждённым происхождением выполните полный crowd export в `crowd/results/final_with_provenance.json` и `crowd/results/annotations.jsonl`; вместе с ним сохраняется `audit_events.json`. Текущий результат имеет визуальный аудит всех 400 изображений. В отдельной копии проекта очередь полного аудита создаётся так; готовый аудит не перезаписывать:

```bash
.venv-models/bin/python scripts/make_audit_queue.py --manifest data/main_manifest.csv --annotations crowd/results/annotations.jsonl --audit-events crowd/results/audit_events.json --all-images --output crowd/results/audit_queue.pending.json
```

В каждой строке аудита нужны `reviewed_by`, честный `reviewer_kind` (`human` или `assistant`), `verdict` и `reason`. Для `correct` проверяются `boxes_before_audit`; исправления должны совпадать с финальным экспортом и иметь соответствующую доказанную цепочку принятия. Обычная ассистентская коррекция требует свежего независимого review; отдельный разрешённый командой режим `team_assisted_adjudication` требует полного пакета доказательств и явно сохраняет `independent_human_verification=false`. Если версия или геометрия после просмотра изменились, старый аудит не переносится автоматически. Итоговая очередь собирается из реально выполненных просмотров и доказательств через `scripts/merge_annotation_audit.py`; пустые строки нельзя объявлять проверенными. Для текущего смешанного эталона проверены все 400 фото, а не только исходный минимум из 40 случайных плюс спорные случаи.

Историческое сравнение трёх обязательных моделей и первого эксперимента DINO воспроизводится командами ниже в отдельной копии. Его `selection.json` и `exam_selected/` уже завершены и относятся к первой посылке 8/10; новый вариант OWLv2 имеет отдельные команды и выходы выше:

```bash
.venv-models/bin/python -m models.compare --runs models/runs/baseline/dino models/runs/baseline/owlv2 models/runs/baseline/qwen models/runs/dino_threshold_035 --gold crowd/results/annotations.jsonl --gold-provenance crowd/results/final_with_provenance.json --audit-report crowd/results/audit_queue.json --audit-events crowd/results/audit_events.json --manifest data/main_manifest.csv --group-column source_taxon_group --output models/selection.json
.venv-models/bin/python -m models.run_frozen --selection models/selection.json --manifest data/exam/manifest.csv --output models/runs/exam_selected --offline
.venv-models/bin/python -m models.validate models/runs/exam_selected/predictions.jsonl --manifest data/exam/manifest.csv
```

`compare` проверяет совпадение JSONL с подробным экспортом и доказательства каждого режима: два разных независимых принимающих review, реальное человеческое разрешение спора с подтверждением либо разрешённое ассистентское adjudication с полным пакетом SHA/source/before/after и исходными crowd-ответами. В последнем режиме человеческие исторические голоса не выдаются за проверку новой финальной геометрии. Обычная ассистентская коррекция сохраняет требование двух свежих human review; отдельный аудит ассистента сам по себе не заменяет ни одну цепочку принятия. Незавершённый, поддельный или устаревший аудит блокирует выбор. Подтверждения, раскрытые режимы и SHA сохраняются в файле selection.

`run_frozen` запрещает пересечение ID командной выборки и экзамена. После прерывания запустите ту же команду с `--resume`; сохранённые параметры, checkpoint, код и версии должны совпадать. Технические ошибки не становятся пустыми ответами и блокируют готовность. Первый отправленный файл DINO — `models/runs/exam_selected/predictions.jsonl` (8/10); текущий отправленный файл OWLv2 — `models/runs/exam_owlv2_045_20261119/predictions.jsonl` (10/10). Оба имеют завершённый `frozen_selection.json` с результатом проверки и SHA выбора. В Контест загружены автоматические JSONL без ручного изменения рамок, компилятор — `(make) python-handbook`.

На другом компьютере `run_frozen` по умолчанию использует локальный `models/cache`; иной каталог задаётся `--cache-dir /path/to/local/cache`. Это меняет только место хранения тех же весов, а не checkpoint или настройки модели. Ссылка эксперимента на baseline хранится также относительно каталога эксперимента, поэтому сохранённое сравнение работает после переноса проекта. Старые абсолютные пути в provenance остаются записью исходной машины.

Выбор — максимальный F1@0.50, при равенстве меньшее суммарное время inference. Проверяется полный набор ID. По умолчанию также вычисляются метрики по группам `source_taxon_group` из manifest; это группы исходных наблюдений, а наличие объектов и пустых изображений определяется итоговым эталоном с раскрытым смешанным происхождением. Ошибки выбранной модели блокируют экзамен. `run_frozen` сохраняет checkpoint, prompt и параметры выбранного запуска; ручные правки экзаменационных рамок не предусмотрены. До появления полного проверяемого gold нет ни официального выбора модели, ни подтверждённых метрик качества.

## Первичные источники

- [Официальная карточка GroundingDINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) и [API Transformers](https://huggingface.co/docs/transformers/model_doc/grounding-dino): загрузчик, разделение текстовых классов точками, postprocessing.
- [Официальная карточка OWLv2 base](https://huggingface.co/google/owlv2-base-patch16-ensemble): text queries, pixel xyxy и processor.
- [Официальная карточка Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct): Transformers Qwen3VLForConditionalGeneration, multimodal chat template и generation. Формат bbox_2d 0…1000 задаётся нашим сохранённым prompt и строго проверяется parser.
- [Карточка MLX 4-bit](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit) указывает исходный официальный Qwen и конвертацию MLX-VLM 0.3.4; [код MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) задаёт API локальной загрузки и генерации.

Ссылки проверены 16 ноября 2026 года. Полный текст prompt и фактические параметры находятся в `config.json` каждого завершённого запуска; для производных порогов сохраняется `experiment.json` со ссылкой и SHA исходного baseline. README отдельно описывает начальную конфигурацию и исследовательское дополнение 19 ноября.
