# Документы и подтверждения

| Файл | Что внутри |
| --- | --- |
| [dataset.md](dataset.md) | Состав датасета, проверки данных, ограничения выборки |
| [experiment_plan.md](experiment_plan.md) | План сравнения моделей, записанный до получения разметки, и дополнение про порог OWLv2 |
| [pilot.json](pilot.json), [pilot_photo_ids.json](pilot_photo_ids.json) | 20 фото пилота, запущенного до основной разметки |
| [worker_exam_results.json](worker_exam_results.json) | Итоги экзамена bbox: 28 из 30 разметчиков набрали не меньше 4 из 5 |
| [expenses.csv](expenses.csv) | Расходы по статьям, 846,09 ₽ с комиссией |
| [platform_status.json](platform_status.json) | Состояние пулов на 18 ноября: все закрыты, остаток 3,91 ₽ |
| [near_duplicates.json](near_duplicates.json) | Пара похожих сцен, оставленных в датасете |
| [model_errors.json](model_errors.json) | Разбор ошибок DINO по размеру объектов и проверка Qwen |
| [contest_submissions.json](contest_submissions.json) | Обе посылки в Контест: DINO 0,35 (8/10) и OWLv2 0,45 (10/10) |

## Подтверждения разметки

В `final/` лежат материалы, по которым `scripts/verify_package.py` проверяет происхождение каждой итоговой рамки. Папки названы по SHA256 своего содержимого: на эти пути ссылаются итоговые файлы разметки.

- `human_review_evidence/` — ответы человека при разборе спорных случаев;
- `assisted_review_evidence/` — 56 спорных случаев, которые разобрал ассистент (языковая модель): исходные ответы, вердикты и изменения рамок;
- `audit_evidence_final_20261118_1637/` — снимки визуального аудита всех 400 фото и решения по 25 неоднозначным случаям.
