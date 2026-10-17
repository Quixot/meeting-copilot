"""Labeled M19B.1 development hard negatives over the observed M19A meetings."""

from meeting_copilot_backend.meeting_search_eval_data import EvalQuery

HARD_NEGATIVES = (
    EvalQuery(
        "D01", "en", "no_answer_hard", "Who decided to retain Redis jobs for ninety days?", ()
    ),
    EvalQuery("D02", "ru", "no_answer_hard", "Где решили удалять объекты MinIO через неделю?", ()),
    EvalQuery(
        "D03", "en", "no_answer_hard", "Did Alex schedule refresh-token rotation for Thursday?", ()
    ),
    EvalQuery(
        "D04", "ru", "no_answer_hard", "Кто назначил Ирине проверку прав бакета во вторник?", ()
    ),
    EvalQuery(
        "D05",
        "en",
        "no_answer_hard",
        "Which meeting approved a 503 health response for a Redis outage?",
        (),
    ),
    EvalQuery("D06", "ru", "no_answer_hard", "Когда договорились хранить записи встреч год?", ()),
    EvalQuery(
        "D07",
        "en",
        "no_answer_hard",
        "Who committed to move Celery workers from Redis to Kafka?",
        (),
    ),
    EvalQuery(
        "D08", "ru", "no_answer_hard", "Где решили отказаться от PostgreSQL ради MongoDB?", ()
    ),
    EvalQuery(
        "D09",
        "en",
        "no_answer_hard",
        "Was MinIO multipart upload encryption disabled by decision?",
        (),
    ),
    EvalQuery("D10", "ru", "no_answer_hard", "Кто должен закончить индекс pgvector к субботе?", ()),
    EvalQuery(
        "D11",
        "en",
        "no_answer_hard",
        "Which action assigned Sam the Docker Compose guide by Monday?",
        (),
    ),
    EvalQuery(
        "D12", "ru", "no_answer_hard", "Какой срок удаления токенов доступа был утверждён?", ()
    ),
    EvalQuery(
        "D13",
        "en",
        "no_answer_hard",
        "Did the team approve permanent storage of meeting transcripts?",
        (),
    ),
    EvalQuery(
        "D14", "ru", "no_answer_hard", "Кто согласился отключить проверки здоровья FastAPI?", ()
    ),
    EvalQuery(
        "D15",
        "en",
        "no_answer_hard",
        "Which unresolved question asks whether billing locks should remain forever?",
        (),
    ),
    EvalQuery(
        "D16", "ru", "no_answer_hard", "Где назначили Павлу переход контейнеров на Kubernetes?", ()
    ),
)
