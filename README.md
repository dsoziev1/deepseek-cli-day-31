# День 31 — ассистент разработчика (DeepSeek-харнес)

Терминальный ассистент разработчика **на DeepSeek** (аналог Claude Code, но без
Claude), который **понимает проект** и помогает его развивать. Работает НАД
целевым проектом (по умолчанию `/home/denis/sso-auth0`): отвечает на вопросы по
его документации (**RAG**) и знает состояние репозитория (**MCP**: git/файлы).

```
$ python3 assistant.py
sso-dev> /branch
  master
sso-dev> как устроен provisioning.py?
  · роутинг → code
  → читает реальный файл и объясняет create_app по шагам
sso-dev> какие политики OWASP покрывает проект?
  · роутинг → docs (RAG) → ответ с цитатами [S1][S4]
```

## Архитектура

**Оркестратор** одним вызовом DeepSeek выбирает суб-ассистента и делегирует:

| ассистент | что делает | движок |
|---|---|---|
| **docs** | Q&A по проекту (README/docs/schemas), цитаты `[Sn]`, честный «нет в доках» | RAG (fastembed + DeepSeek) |
| **git** | ветка, статус, diff, лог, изменённые файлы | MCP `git_*` |
| **code** | список/чтение/поиск файлов, объяснение кода | MCP `fs_*` |
| **run** | синтаксическая проверка всех `.py` | MCP `run_checks` |

- **RAG**: `ingest.py` индексирует README + `docs/*.md` + `schemas/*` целевого
  проекта; retrieval локальный (fastembed `bge-small`, офлайн) + опциональный
  cross-encoder reranking; ответ генерирует DeepSeek строго по источникам.
- **MCP**: `mcp_server.py` (на базе mcpbase дня 20) поднимается stdio-подпроцессом,
  все инструменты read-only и работают в каталоге целевого проекта.
- **LLM**: только облачный DeepSeek (`.env` → `DEEPSEEK_API_KEY`). Без Claude.

## Быстрый старт

```bash
cd deepseek-cli-day31
cp .env.example .env         # впиши DEEPSEEK_API_KEY
pip install -r requirements.txt
python3 ingest.py            # собрать индекс по докам проекта (один раз)
python3 assistant.py         # запустить REPL   (или: bash run.sh)
# другой проект: python3 assistant.py --target /path/to/project
```

## Команды REPL

`/help [вопрос]` · `/ask <вопрос>` · `/branch` · `/status` · `/diff [path]` ·
`/log [n]` · `/files [subdir]` · `/read <path>` · `/grep <шаблон>` · `/check` ·
`/agents` · `/reindex` · `/reset` · `/target` · `/quit`.
Просто текст без слэша → оркестратор сам выберет ассистента.

## Файлы

```
config.py          # целевой проект, индекс, DeepSeek, параметры RAG
ingest.py rag.py   # индексация докладной базы + grounded-ответ с цитатами
mcp_server.py      # MCP-инструменты git/fs/run (read-only, cwd = проект)
mcp_client.py      # SyncMCP — stdio-мост к серверу (порт из дня 20)
agents.py          # оркестратор + суб-ассистенты (docs/git/code/run)
chat_agent.py llm_client.py            # function-calling агент + DeepSeek (день 20)
embeddings.py index_io.py chunking.py rerank.py md_extract.py htmlextract.py  # RAG-стек (дни 21/24/25)
assistant.py run.sh                    # CLI REPL
docs/USAGE.md                          # подробное руководство
```

## Безопасность

Инструменты MCP только читают проект (`run_checks` синтаксически проверяет `.py`
через `compile()`, без записи). Пути в `fs_read`/`fs_*` не выходят за пределы
проекта. Секрет DeepSeek — в `.env` (в `.gitignore`), публикуется только
`.env.example`. `index/` и `cache/` gitignored (пересобираются `ingest.py`).
