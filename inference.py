"""
Скрипт инференса для LLM Qwen2.5:0.5B через Ollama.
Отправляет 10 запросов на локальный сервер Ollama и генерирует Markdown-отчёт.
"""

import time
import requests
from pathlib import Path
from datetime import datetime


OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:0.5b"
REPORT_PATH = Path("report.md")

QUERIES = [
    "В чём разница между списком и кортежем в Python?",
    "Объясни концепцию рекурсии на простом примере.",
    "Какова столица Австралии?",
    "Опиши в одном предложении, как образуются чёрные дыры.",
    "Напиши двустрочное стихотворение об осеннем дожде.",
    "Если все розы — цветы, а некоторые цветы быстро вянут, можно ли сказать, что все розы быстро вянут?",
    "Переведи фразу 'Доброе утро, хорошего дня!' на испанский язык.",
    "Этично ли нарушить небольшое правило ради предотвращения большего вреда? Ответь кратко.",
    "Перечисли три основных ингредиента классической пиццы маргарита.",
    "Какова приблизительная скорость света в метрах в секунду?",
]


def check_server_health(base_url: str) -> bool:
    """
    Проверяет доступность сервера Ollama.

    Args:
        base_url: Базовый URL сервера Ollama (например, 'http://localhost:11434').

    Returns:
        True если сервер отвечает успешно, False в противном случае.
    """
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def check_model_available(model: str, base_url: str) -> bool:
    """
    Проверяет, что указанная модель скачана и доступна в Ollama.

    Args:
        model: Идентификатор модели (например, 'qwen2.5:0.5b').
        base_url: Базовый URL сервера Ollama.

    Returns:
        True если модель найдена в списке загруженных моделей, False иначе.
    """
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        models = response.json().get("models", [])
        return any(model in m.get("name", "") for m in models)
    except requests.exceptions.RequestException:
        return False


def send_query(query: str, model: str, base_url: str) -> str:
    """
    Отправляет один запрос на сервер Ollama и возвращает ответ модели.

    Args:
        query: Текст запроса к модели.
        model: Идентификатор модели в Ollama (например, 'qwen2.5:0.5b').
        base_url: Базовый URL сервера Ollama.

    Returns:
        Ответ модели в виде строки или сообщение об ошибке при сбое.
    """
    payload = {
        "model": model,
        "prompt": query,
        "stream": False,
    }
    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.exceptions.RequestException as exc:
        return f"[ОШИБКА] {exc}"


def run_inference(queries: list[str], model: str, base_url: str) -> list[dict]:
    """
    Прогоняет инференс по всем запросам и собирает пары запрос-ответ.

    Args:
        queries: Список текстовых запросов к модели.
        model: Идентификатор модели в Ollama.
        base_url: Базовый URL сервера Ollama.

    Returns:
        Список словарей с ключами 'query' и 'response'.
    """
    results = []
    for idx, query in enumerate(queries, start=1):
        print(f"[{idx}/{len(queries)}] {query[:70]}...")
        response = send_query(query, model, base_url)
        results.append({"query": query, "response": response})
        time.sleep(0.3)
    return results


def save_report(results: list[dict], model: str, path: Path) -> None:
    """
    Сохраняет результаты инференса в Markdown-файл в виде двухколоночной таблицы.

    Args:
        results: Список словарей с ключами 'query' и 'response'.
        model: Название модели для заголовка отчёта.
        path: Путь к выходному Markdown-файлу.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        "# Отчёт инференса\n",
        f"**Модель:** `{model}`  ",
        f"**Дата:** {timestamp}  ",
        f"**Количество запросов:** {len(results)}\n",
        "| # | Запрос к LLM | Вывод LLM |",
        "|---|-------------|-----------|",
    ]
    for i, record in enumerate(results, start=1):
        query = record["query"].replace("|", "\\|")
        response = record["response"].replace("\n", " ").replace("|", "\\|")
        rows.append(f"| {i} | {query} | {response} |")

    path.write_text("\n".join(rows), encoding="utf-8")
    print(f"\nОтчёт сохранён → {path.resolve()}")


def main() -> None:
    """
    Точка входа: проверяет доступность сервера и модели, запускает инференс, сохраняет отчёт.
    """
    print(f"Подключение к Ollama по адресу {OLLAMA_BASE_URL} ...")
    if not check_server_health(OLLAMA_BASE_URL):
        print("ОШИБКА: сервер Ollama не запущен. Запустите командой:\n  ollama serve")
        return

    print(f"Сервер доступен. Проверка модели '{MODEL_NAME}' ...")
    if not check_model_available(MODEL_NAME, OLLAMA_BASE_URL):
        print(f"ОШИБКА: модель '{MODEL_NAME}' не найдена. Скачайте её командой:\n  ollama pull {MODEL_NAME}")
        return

    print(f"Модель найдена. Запуск инференса...\n")
    results = run_inference(QUERIES, MODEL_NAME, OLLAMA_BASE_URL)
    save_report(results, MODEL_NAME, REPORT_PATH)
    print("Готово.")


if __name__ == "__main__":
    main()
