# Ашечки | SciAudit

Проверяем, помогает ли поиск по статье и отдельная перепроверка улучшить ответы одной и той же языковой модели. Входом служат утверждение и структурированный полный текст статьи, выходом служат вердикт, ID доказательств и короткое обоснование.

Основной прогон готов. В репозитории есть [согласованная разметка](data/submission/final_annotations.jsonl), [ответы обычной Qwen](data/submission/llm_raw.jsonl), [ответы агента](data/submission/agent_raw.jsonl) и [отчёт со сравнением](reports/report.md). Обычная Qwen совпала с согласованными вердиктами в 8 случаях из 12, агент в 7.

Для [теста устойчивости](data/drafts/robustness/) готовы все 16 ответов. Перефразировки остаются черновыми до независимой проверки смысла.

## Установка и запуск

Установите зависимости в окружении Python 3.10+ и запускайте команды из корня репозитория.

```bash
python -m pip install -r requirements.txt
```

Для общего эксперимента планируется Qwen2.5-7B-Instruct GGUF `Q4_K_M`. Запустите [официальный сервер llama.cpp](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF#quickstart) локально или используйте совместимый сервер с этой моделью. В примере ниже имя модели фиксируется параметром `--alias`.

```bash
llama-server -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --host 127.0.0.1 --port 8080 --ctx-size 8192 --alias qwen2.5-7b-q4
```

В другом терминале задайте адрес сервера и модель. Если внешний сервер требует ключ, используйте переменную `SCIAUDIT_API_KEY` в окружении.

```bash
export SCIAUDIT_API_BASE=http://127.0.0.1:8080/v1
export SCIAUDIT_MODEL=qwen2.5-7b-q4
python run.py --method baseline --input data/examples/inputs.jsonl --output outputs/demo_baseline.jsonl
python run.py --method agent --input data/examples/inputs.jsonl --output outputs/demo_agent.jsonl
```

Короткий тест можно выполнить с уже скачанной моделью Transformers, указав `--local-model /path/to/snapshot`. Для сравнения на реальных статьях фиксируются одна модель, одна квантизация и одинаковые ограничения контекста и ответа для обоих режимов.

## Воспроизведение эксперимента

В `data/submission/inputs.jsonl` есть 12 утверждений, по шесть на статью. `data/submission/manual.jsonl` содержит записи по обеим статьям. Для записей CUB поле `human_minutes` хранит оценку в 3 минуты для каждого утверждения, середину указанного участницей диапазона 1–5 минут. Индивидуальные времена не замерялись. Время проверки ответов моделей записывается отдельно и используется при сравнении методов.

```bash
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind annotation --path data/submission/manual.jsonl --inputs data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
```

До просмотра ответов моделей соберите самостоятельную разметку по обеим статьям. Используйте синтетический пример и CUB для отладки. Контрольную статью IFBench запускайте с зафиксированной версией кода и настройками.

```bash
python run.py --method baseline --input data/submission/inputs.jsonl --output data/submission/llm_raw.jsonl --max-context-chars 6500
python run.py --method agent --input data/submission/inputs.jsonl --output data/submission/agent_raw.jsonl --max-context-chars 6500
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
```

Baseline получает всю статью, если она помещается в лимит, иначе отбирает блоки обычным BM25. Агент извлекает из утверждения имена, метрики и числа, использует их при ранжировании, получает предварительный вердикт и отдельным запросом перепроверяет его. Логи содержат настройки, видимые модели блоки, промежуточные ответы и технические отказы. Техническая ошибка ответа фиксируется в логе, а для такого запуска команда возвращает ненулевой код.

Если локальный сервер ответил с тайм-аутом, повторите команду с тем же набором и теми же настройками модели. Укажите файл прошлого прогона через `--resume-log`, новый файл для лога через `--log` и при необходимости увеличьте `--request-timeout`. Валидные ответы из предыдущего прогона будут использованы повторно.

После проверки ответов моделей отдельно запишите исправления и реальное время в `llm_corrected.jsonl` и `agent_corrected.jsonl`. Черновики `data/drafts/reviews_for_*.jsonl` перечисляют примеры для независимой проверки. После сверки с оригиналом заполните поля, соберите `reviews.jsonl` и согласуйте `final_annotations.jsonl`. Скрипт метрик возвращает точность вердиктов, micro-precision и micro-recall по ID блоков, случаи ошибок и статистику исправлений.

В правках обычной Qwen сохранены значения времени от 1,5 до 2,5 минуты. В правках агента одна минута на ответ остаётся ориентировочной оценкой. Эти значения нельзя использовать для сравнения скорости методов.

```bash
python scripts/score.py --inputs data/submission/inputs.jsonl --gold data/submission/final_annotations.jsonl --pred data/submission/llm_raw.jsonl --corrected data/submission/llm_corrected.jsonl
python scripts/score.py --inputs data/submission/inputs.jsonl --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --corrected data/submission/agent_corrected.jsonl
```

Добавьте `--paper-id IFBENCH`, чтобы отдельно увидеть результат на контрольной статье. Совпадение ID измеряет согласие по блокам и может не засчитывать другое корректное доказательство того же утверждения, поэтому выбранные ошибки нужны и для качественного разбора.

До согласования итогов можно предварительно сравнить ответы с ручными записями. В этом случае передайте `--gold data/submission/manual.jsonl --reference manual`.

## Устойчивость

Подготовьте минимум восемь строк с полями `instance_id`, `paraphrase`, `author_id`, `checked_by` и `semantic_equivalence_checked`. Укажите второго участника и выставьте `true` после проверки, что смысл каждой перефразировки сохранился. Скрипт автоматически создаёт второй вариант с изменёнными пробелами и переносами в статье и проверяет сохранение слов и ID блоков.

```bash
python scripts/robustness.py prepare --inputs data/submission/inputs.jsonl --checked-paraphrases data/robustness/checked_paraphrases.jsonl --output-dir data/robustness
python run.py --method agent --input data/robustness/inputs.jsonl --output data/robustness/predictions.jsonl --max-context-chars 6500
python scripts/robustness.py compare --original data/submission/agent_raw.jsonl --variants data/robustness/predictions.jsonl --manifest data/robustness/manifest.jsonl --gold data/submission/final_annotations.jsonl --inputs data/submission/inputs.jsonl --variant-inputs data/robustness/inputs.jsonl
```

Фиксируйте одинаковые настройки основного и дополнительных запусков. Используйте доли неизменных вердиктов и наборов ID, точность до и после, а также два примера, чтобы объяснить влияние перефразировки или форматирования.

Чтобы повторить предварительную проверку поиска, соберите черновые варианты и сравните выбранные блоки. В манифесте перефразировки при этом сохраняют статус непроверенных.

```bash
python scripts/robustness.py prepare --inputs data/submission/inputs.jsonl --checked-paraphrases data/drafts/paraphrases.jsonl --output-dir data/drafts/robustness --draft
python scripts/robustness.py retrieval --inputs data/submission/inputs.jsonl --variant-inputs data/drafts/robustness/inputs.jsonl --manifest data/drafts/robustness/manifest.jsonl
```
