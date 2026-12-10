# Ашечки | SciAudit

SciAudit проверяет научные утверждения по тексту статьи. На входе — утверждение и статья, разбитая на блоки с постоянными ID. На выходе — вердикт, ссылки на блоки и краткое обоснование.

Мы сравнили обычную Qwen за один запрос и агента, который отдельно ищет доказательства, выносит вердикт и перепроверяет его. На 12 утверждениях обычная Qwen совпала с согласованной разметкой в **8 случаях**, агент — в **7**. Все сырые ответы и результаты человеческой проверки сохранены. [Отчёт](reports/report.md) · [Вклад участниц](reports/contributions.md)

## Что где лежит

| Путь | Содержимое |
|---|---|
| [`data/papers/`](data/papers/) | Полные машиночитаемые тексты CUB и IFBench, источники и лицензии. |
| [`data/submission/`](data/submission/) | Утверждения (`inputs.jsonl`), источники (`paper_sources.jsonl`), ручная разметка (`manual.jsonl`), исходные ответы и человеческие исправления (`llm_*.jsonl`, `agent_*.jsonl`), взаимная проверка (`reviews.jsonl`) и итоговая разметка (`final_annotations.jsonl`). |
| [`data/robustness/`](data/robustness/) | Восемь подтверждённых перефразировок, 16 вариантов входа, манифест и сохранённые ответы агента. `original_inputs.jsonl` ссылается на версии статей из прогона. |
| [`src/`](src/) и [`run.py`](run.py) | Поиск, запросы к модели, проверка структуры ответов и запуск обоих методов. |
| [`logs/`](logs/) и [`reports/`](reports/) | Промежуточные шаги и настройки прогонов, расчёты устойчивости, отчёт и распределение вклада. |

## Проверка результатов без запуска модели

Запускайте команды **из корня репозитория `ashechky`**. Пример для Bash и Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/check_submission.py --data-dir data/submission
```

На экране должно появиться `All submission records are present and valid.` Для пересчёта основного сравнения и времени человеческой проверки:

```bash
python scripts/score.py --inputs data/submission/inputs.jsonl \
  --gold data/submission/final_annotations.jsonl \
  --pred data/submission/llm_raw.jsonl --corrected data/submission/llm_corrected.jsonl

python scripts/score.py --inputs data/submission/inputs.jsonl \
  --gold data/submission/final_annotations.jsonl \
  --pred data/submission/agent_raw.jsonl --corrected data/submission/agent_corrected.jsonl
```

Обе команды печатают JSON с точностью вердиктов, совпадением ID доказательств и статистикой исправлений. Добавьте `--paper-id IFBENCH`, чтобы оставить только контрольную статью.

Финальный расчёт устойчивости по сохранённым ответам:

```bash
python scripts/robustness.py compare \
  --original data/submission/agent_raw.jsonl \
  --variants data/robustness/predictions.jsonl \
  --manifest data/robustness/manifest.jsonl \
  --gold data/submission/final_annotations.jsonl \
  --inputs data/robustness/original_inputs.jsonl \
  --variant-inputs data/robustness/inputs.jsonl
```

Ожидаемый отчёт по всем 16 вариантам — [`reports/robustness_metrics.json`](reports/robustness_metrics.json).

## Новый прогон модели

В эксперименте использовали [Qwen2.5-7B-Instruct GGUF `Q4_K_M`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) и локальный [сервер llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) с интерфейсом Chat Completions. Быстрый запуск сервера, если `llama-server` уже установлен:

```bash
llama-server -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M \
  --host 127.0.0.1 --port 8080 --ctx-size 8192 --parallel 1 \
  --seed 42 --alias qwen2.5-7b-q4
```

Для воспроизведения сохранённого эксперимента используйте сборку llama.cpp `b12977` и GGUF из ревизии `bb5d59e`: укажите путь к этому файлу через `-m` вместо `-hf`. Версия кода для экспериментального прогона — [`105bdd9`](https://github.com/an3chka/ashechky/commit/105bdd9f956ce947849b28f4db923b05a66153b6). В текущем репозитории сохранена копия исходного IFBench с того прогона, на неё ссылается `data/robustness/original_inputs.jsonl`.

Во втором терминале из корня репозитория активируйте то же окружение и проверьте подключение на синтетическом примере:

```bash
source .venv/bin/activate
export SCIAUDIT_API_BASE=http://127.0.0.1:8080/v1
export SCIAUDIT_MODEL=qwen2.5-7b-q4

python run.py --method baseline --input data/examples/inputs.jsonl \
  --output outputs/demo_baseline.jsonl --log outputs/demo_baseline.log.jsonl
python run.py --method agent --input data/examples/inputs.jsonl \
  --output outputs/demo_agent.jsonl --log outputs/demo_agent.log.jsonl
```

Каждая команда записывает одну строку ответа и лог. Для внешнего совместимого сервера с авторизацией задайте ключ через `SCIAUDIT_API_KEY`.

Для прогона на всех 12 исходных утверждениях команды ниже сохраняют новые файлы в `outputs/`:

```bash
python run.py --method baseline --input data/robustness/original_inputs.jsonl \
  --output outputs/llm_raw.jsonl --log outputs/llm_run.log.jsonl \
  --max-context-chars 6500 --max-output-tokens 384

python run.py --method agent --input data/robustness/original_inputs.jsonl \
  --output outputs/agent_raw.jsonl --log outputs/agent_run.log.jsonl \
  --max-context-chars 6500 --max-output-tokens 384

python scripts/validate.py --kind prediction --path outputs/agent_raw.jsonl \
  --inputs data/robustness/original_inputs.jsonl
```

Обычная Qwen делает один запрос на утверждение, агент — два. При тайм-ауте предыдущий лог можно передать через `--resume-log`, а для нового лога указать отдельный путь через `--log`. При необходимости увеличьте `--request-timeout`. Для отдельного прогона устойчивости используйте `--input data/robustness/inputs.jsonl` с теми же настройками агента и отдельными путями вывода и лога.
