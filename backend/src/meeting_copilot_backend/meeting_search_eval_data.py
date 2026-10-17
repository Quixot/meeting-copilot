"""Frozen synthetic M19A meeting corpus and query labels, independent of the KB."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalMeeting:
    key: str
    language: str
    transcript: tuple[str, str]
    summary: str
    decisions: tuple[str, ...] = ()
    actions: tuple[tuple[str, str | None, str | None], ...] = ()
    questions: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalQuery:
    key: str
    language: str
    kind: str
    text: str
    relevant: tuple[str, ...]
    failure_hint: str = "lexical mismatch / paraphrase"


MEETINGS = (
    EvalMeeting(
        "M01",
        "en",
        (
            "The PostgreSQL migration needs an Alembic revision.",
            "We can deploy the column before moving the data.",
        ),
        "PostgreSQL schema rollout plan.",
        ("Use an expand and contract Alembic migration.",),
        (("Alex will review the migration by Friday.", "Alex", "Friday"),),
    ),
    EvalMeeting(
        "M02",
        "ru",
        (
            "Обсудили миграции PostgreSQL для новой схемы.",
            "Сначала проверим откат в тестовой базе.",
        ),
        "План миграции базы данных.",
        ("Откат тестовой схемы обязателен.",),
        (("Ирина проверит Alembic в понедельник.", "Ирина", "понедельник"),),
    ),
    EvalMeeting(
        "M03",
        "en",
        (
            "Access token expires before the refresh token.",
            "The client should rotate credentials after a successful refresh.",
        ),
        "Authentication token lifetime review.",
        ("Set access token expiry to fifteen minutes.",),
        (("Maya will test refresh token rotation.", "Maya", "Tuesday"),),
    ),
    EvalMeeting(
        "M04",
        "ru",
        ("Токен доступа истекает раньше токена обновления.", "Нужна ротация токенов после входа."),
        "Обсудили сроки действия токенов.",
        ("Включить ротацию токенов обновления.",),
        (("Олег проверит вход в пятницу.", "Олег", "пятница"),),
    ),
    EvalMeeting(
        "M05",
        "en",
        (
            "MinIO multipart uploads failed when a part was retried.",
            "The checksum can detect a damaged upload.",
        ),
        "MinIO upload reliability.",
        ("Require a checksum for multipart uploads.",),
        (("Nora will test MinIO uploads.", "Nora", "Friday"),),
    ),
    EvalMeeting(
        "M06",
        "ru",
        ("Загрузки MinIO используют отдельные бакеты.", "Права на бакеты нужно ограничить."),
        "Хранение файлов в MinIO.",
        ("Оставить приватные бакеты для загрузок.",),
        (("Анна проверит загрузку в среду.", "Анна", "среда"),),
    ),
    EvalMeeting(
        "M07",
        "en",
        ("Celery workers consume jobs from Redis.", "A larger queue needs bounded concurrency."),
        "Celery and Redis worker capacity.",
        ("Set Celery worker concurrency to four.",),
        (("Alex will configure Redis workers by Friday.", "Alex", "Friday"),),
    ),
    EvalMeeting(
        "M08",
        "ru",
        ("Воркеры Celery читают задачи из Redis.", "Повторные задачи не должны теряться."),
        "Надёжность очереди Redis.",
        ("Ограничить повторные попытки Celery.",),
        (("Борис проверит воркеры в четверг.", "Борис", "четверг"),),
    ),
    EvalMeeting(
        "M09",
        "en",
        (
            "The FastAPI health endpoint returned an error during deploy.",
            "Readiness and liveness should be separate.",
        ),
        "Health endpoint contract.",
        ("Return HTTP 200 only when the service is ready.",),
        (("Sam will update the FastAPI health check.", "Sam", None),),
    ),
    EvalMeeting(
        "M10",
        "ru",
        (
            "Эндпоинт здоровья не проверяет PostgreSQL.",
            "Проверка готовности должна учитывать базу.",
        ),
        "Проверки состояния сервиса.",
        ("Добавить проверку базы в эндпоинт здоровья.",),
        (("Дина обновит маршрут /health.", "Дина", None),),
    ),
    EvalMeeting(
        "M11",
        "en",
        (
            "Docker Compose starts the local services.",
            "Profiles can separate optional infrastructure.",
        ),
        "Local Docker Compose setup.",
        ("Use Compose profiles for optional services.",),
        (("Jordan will document the compose file.", "Jordan", None),),
    ),
    EvalMeeting(
        "M12",
        "ru",
        ("Docker Compose запускает Redis и MinIO.", "Контейнеры должны ждать проверки готовности."),
        "Локальное окружение Docker Compose.",
        ("Добавить healthchecks в Compose.",),
        (("Павел проверит запуск контейнеров.", "Павел", None),),
    ),
    EvalMeeting(
        "M13",
        "en",
        (
            "We compared pgvector search with exact retrieval.",
            "Embedding generation still needs a held-out benchmark.",
        ),
        "pgvector and embedding evaluation.",
        ("Benchmark embeddings before changing retrieval.",),
        (("Lena will measure pgvector latency.", "Lena", None),),
    ),
    EvalMeeting(
        "M14",
        "ru",
        ("Размерность эмбеддингов влияет на индекс pgvector.", "Нужны отдельные измерения памяти."),
        "Индекс векторного поиска.",
        ("Оставить размерность 384 до нового теста.",),
        (("Лена проверит память индекса.", "Лена", None),),
    ),
    EvalMeeting(
        "M15",
        "en",
        (
            "Meeting transcripts contain sensitive project details.",
            "We need a retention period for accepted speech.",
        ),
        "Transcript retention policy discussion.",
        ("Keep transcripts for thirty days.",),
        (("Mira will document retention.", "Mira", None),),
    ),
    EvalMeeting(
        "M16",
        "ru",
        (
            "Срок хранения записей встреч пока не определён.",
            "Автоматическое удаление требует отдельной проверки.",
        ),
        "Обсуждение хранения записей.",
        ("Хранить записи четырнадцать дней.",),
        (("Мира уточнит правила удаления.", "Мира", None),),
    ),
    EvalMeeting(
        "M17",
        "en",
        ("The landing page uses a dark color palette.", "Design review should cover typography."),
        "Website design discussion.",
        ("Use the blue palette for the next mockup.",),
        (("Casey will update the layout.", "Casey", None),),
    ),
    EvalMeeting(
        "M18",
        "ru",
        ("Обсудили кофе и место встречи команды.", "Погода может изменить план прогулки."),
        "План неформальной встречи.",
        ("Выбрать кафе рядом с офисом.",),
        (("Катя забронирует стол.", "Катя", None),),
    ),
    EvalMeeting(
        "M19",
        "en",
        (
            "MinIO uploads can fail inside a Celery worker.",
            "Redis retries created duplicate objects.",
        ),
        "Upload retry behavior for workers.",
        ("Limit MinIO upload retries to three.",),
        (("Alex will audit duplicate uploads.", "Alex", "Monday"),),
    ),
    EvalMeeting(
        "M20",
        "ru",
        (
            "Кэш Redis влияет на эндпоинт здоровья.",
            "Сигнал тревоги должен отличать сбой кэша от базы.",
        ),
        "Мониторинг Redis и состояния сервиса.",
        ("Добавить оповещение при сбое кэша.",),
        (("Иван настроит alerts.", "Иван", None),),
    ),
    EvalMeeting(
        "M21",
        "en",
        ("We discussed the migration review process.", "The reviewer has not been selected."),
        "Review planning discussion.",
        (),
        (),
        ("Who will review the migration plan?",),
    ),
    EvalMeeting(
        "M22",
        "en",
        (
            "A row lock caused a deadlock in the billing transaction.",
            "The query held locks while waiting for a network call.",
        ),
        "Database incident discussion.",
        (),
        (),
        (),
    ),
    EvalMeeting(
        "M23",
        "ru",
        ("Очередь задач зависла после ночного запуска.", "Причину задержки пока не нашли."),
        "Обсуждение задержки сервиса.",
        (),
        (),
        (),
    ),
    EvalMeeting(
        "M24",
        "en",
        ("The authentication page also supports file uploads.", "A release checklist is needed."),
        "Release checklist discussion.",
        (),
        (("Alex will check the release by Friday.", "Alex", "Friday"),),
        (),
    ),
)


QUERIES = (
    EvalQuery("Q01", "en", "exact", "Alembic migration", ("M01",)),
    EvalQuery("Q02", "ru", "exact", "миграции PostgreSQL", ("M02",)),
    EvalQuery("Q03", "en", "exact", "refresh token expiry", ("M03",)),
    EvalQuery("Q04", "ru", "exact", "ротация токенов", ("M04",)),
    EvalQuery("Q05", "en", "exact", "MinIO multipart uploads", ("M05",)),
    EvalQuery("Q06", "ru", "exact", "бакеты MinIO", ("M06",)),
    EvalQuery("Q07", "en", "multi_term", "Celery Redis workers", ("M07", "M08")),
    EvalQuery("Q08", "ru", "multi_term", "повторные задачи Celery", ("M08",)),
    EvalQuery("Q09", "en", "exact", "health endpoint FastAPI", ("M09",)),
    EvalQuery("Q10", "ru", "exact", "эндпоинт здоровья", ("M10",)),
    EvalQuery("Q11", "en", "exact", "Docker Compose profiles", ("M11",)),
    EvalQuery("Q12", "ru", "exact", "Docker Compose healthchecks", ("M12",)),
    EvalQuery("Q13", "en", "exact", "pgvector embeddings benchmark", ("M13",)),
    EvalQuery("Q14", "ru", "exact", "размерность эмбеддингов", ("M14",)),
    EvalQuery("Q15", "en", "decision", "transcript retention thirty days", ("M15",)),
    EvalQuery("Q16", "ru", "decision", "хранить записи четырнадцать дней", ("M16",)),
    EvalQuery("Q17", "en", "exact", "design color palette", ("M17",)),
    EvalQuery("Q18", "ru", "exact", "кофе кафе", ("M18",)),
    EvalQuery("Q19", "en", "decision", "MinIO upload retries three", ("M19",)),
    EvalQuery("Q20", "ru", "decision", "оповещение сбое кэша", ("M20",)),
    EvalQuery("Q21", "en", "unresolved", "review migration plan", ("M21",)),
    EvalQuery("Q22", "en", "transcript_only", "row lock deadlock", ("M22",)),
    EvalQuery("Q23", "ru", "transcript_only", "очередь задач зависла", ("M23",)),
    EvalQuery("Q24", "en", "owner_due", "Alex due Friday", ("M01", "M07", "M24")),
    EvalQuery(
        "Q25", "en", "natural_question", "What did we decide about MinIO?", ("M05", "M06", "M19")
    ),
    EvalQuery(
        "Q26",
        "en",
        "owner_due",
        "meeting where Alex had something due Friday",
        ("M01", "M07", "M24"),
    ),
    EvalQuery("Q27", "en", "unresolved", "unresolved review question", ("M21",)),
    EvalQuery("Q28", "en", "multi_term", "bucket upload retry", ("M05", "M19")),
    EvalQuery("Q29", "en", "paraphrase", "authentication credential renewal", ("M03", "M04")),
    EvalQuery("Q30", "en", "paraphrase", "background job queue", ("M07", "M08", "M23")),
    EvalQuery("Q31", "en", "paraphrase", "database schema evolution", ("M01", "M02")),
    EvalQuery("Q32", "ru", "paraphrase", "служба проверки состояния", ("M10",)),
    EvalQuery("Q33", "en", "morphology", "worker", ("M07", "M19"), "morphology/tokenization"),
    EvalQuery(
        "Q34", "ru", "morphology", "миграцией PostgreSQL", ("M02",), "morphology/tokenization"
    ),
    EvalQuery("Q35", "en", "no_answer", "nonexistent quantum roadmap", ()),
    EvalQuery("Q36", "en", "no_answer", "invoice payment approval", ()),
    EvalQuery("Q37", "ru", "no_answer", "космический корабль бюджет", ()),
    EvalQuery("Q38", "en", "no_answer", "...", ()),
)
