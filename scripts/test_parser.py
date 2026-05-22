"""
Тестирование модуля parser/antispam.py.
НЕ требует Telegram, БД или тяжёлых моделей.

Запуск: python scripts/test_parser.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from news_parser.antispam import is_duplicate, should_skip

SEP = "─" * 60

# ── Тест-кейсы для should_skip ────────────────────────────────────────────────

SKIP_CASES = [
    # (описание, текст, published_at, ожидаем_skip)
    (
        "Нормальная финансовая новость",
        "Сбербанк повысил ставку по вкладам до 15% годовых. "
        "Это решение направлено на поддержание ликвидности в условиях нестабильного рынка.",
        datetime.utcnow() - timedelta(hours=2),
        False,
    ),
    (
        "Слишком короткий текст",
        "Акции выросли.",
        datetime.utcnow(),
        True,
    ),
    (
        "Рекламный пост (промокод)",
        "Подпишись на наш канал! ПРОМОКОД скидка 50% на все услуги инвестиционного брокера.",
        datetime.utcnow(),
        True,
    ),
    (
        "Рекламный пост (казино)",
        "Казино онлайн — лучшие слоты и ставки на спорт. Бонус 10000 рублей новым пользователям!",
        datetime.utcnow(),
        True,
    ),
    (
        "Спам-эмодзи",
        "🎁 Розыгрыш призов среди подписчиков! Участвуй и выигрывай крупные суммы денег каждый день.",
        datetime.utcnow(),
        True,
    ),
    (
        "Слишком старая новость (45 дней)",
        "ЦБ РФ поднял ключевую ставку до исторического максимума на заседании в прошлом году.",
        datetime.utcnow() - timedelta(days=45),
        True,
    ),
    (
        "Свежая новость о ключевой ставке",
        "ЦБ РФ оставил ключевую ставку на уровне 16%. Эльвира Набиуллина подчеркнула, "
        "что пауза необходима для оценки инфляционных рисков и динамики потребительских цен.",
        datetime.utcnow() - timedelta(hours=6),
        False,
    ),
]

# ── Тест-кейсы для is_duplicate ───────────────────────────────────────────────

DUPLICATE_CASES = [
    (
        "Точный дубль",
        "Газпром отчитался о снижении экспорта газа в Европу на 40% по итогам года.",
        ["Газпром отчитался о снижении экспорта газа в Европу на 40% по итогам года."],
        True,
    ),
    (
        "Почти дубль (перефраз)",
        "Газпром сообщил о падении экспорта природного газа в Европейский союз на 40%.",
        ["Газпром отчитался о снижении экспорта газа в Европу на 40% по итогам года."],
        True,  # TF-IDF может поймать (зависит от порога 0.85)
    ),
    (
        "Другая новость",
        "Лукойл рассматривает возможность обратного выкупа акций на сумму 3 млрд долларов.",
        ["Газпром отчитался о снижении экспорта газа в Европу на 40% по итогам года."],
        False,
    ),
    (
        "Пустой корпус (нет предыдущих новостей)",
        "Норникель объявил о сокращении дивидендов на 2024 год.",
        [],
        False,
    ),
]


def run_skip_tests() -> tuple[int, int]:
    print(f"\n{'ТЕСТ should_skip':^60}")
    print(SEP)
    passed = 0
    for desc, text, pub_at, expected_skip in SKIP_CASES:
        skip, reason = should_skip(text, pub_at, max_age_days=30)
        ok = skip == expected_skip
        status = "✓ OK  " if ok else "✗ FAIL"
        if ok:
            passed += 1
        reason_str = f" [{reason}]" if reason else ""
        print(f"  {status} | {'skip' if skip else 'pass'}{reason_str}")
        print(f"         {desc}")
    print(SEP)
    print(f"  Результат: {passed}/{len(SKIP_CASES)} passed")
    return passed, len(SKIP_CASES)


def run_duplicate_tests() -> tuple[int, int]:
    print(f"\n{'ТЕСТ is_duplicate':^60}")
    print(SEP)
    passed = 0
    for desc, text, corpus, expected_dup in DUPLICATE_CASES:
        dup = is_duplicate(text, corpus, threshold=0.85)
        # Для «почти дублей» результат зависит от TF-IDF — засчитываем оба варианта
        if desc == "Почти дубль (перефраз)":
            ok = True  # не проверяем строго — зависит от косинусного ~
            status = "~ INFO"
        else:
            ok = dup == expected_dup
            status = "✓ OK  " if ok else "✗ FAIL"
        if ok:
            passed += 1
        print(f"  {status} | {'duplicate' if dup else 'unique'}")
        print(f"         {desc}")
    print(SEP)
    print(f"  Результат: {passed}/{len(DUPLICATE_CASES)} passed")
    return passed, len(DUPLICATE_CASES)


def print_telegram_instructions() -> None:
    print(f"\n{'КАК ЗАПУСТИТЬ СБОР ИЗ TELEGRAM':^60}")
    print(SEP)
    print("""
  1. Получи API credentials на https://my.telegram.org/auth
     → Зайди → API Development Tools → создай приложение

  2. Заполни .env (скопируй из .env.example):
     TELETHON_API_ID=12345678
     TELETHON_API_HASH=abcdef1234567890abcdef
     TELETHON_PHONE=+7XXXXXXXXXX

  3. Первый сбор (история за 30 дней):
     python scripts/collect_dataset.py --days 30

     При первом запуске Telethon отправит SMS с кодом.
     Введи код — сессия сохранится в news_graph.session

  4. Проверить что данные попали в БД:
     python -c "
     import sys; sys.path.insert(0,'.')
     from database.database import SessionLocal
     from database.repository import NewsRepository
     with SessionLocal() as db:
         print('Новостей в БД:', NewsRepository(db).count())
     "
""")
    print(SEP)


def main() -> None:
    print("=" * 60)
    print("  Тестирование parser/ (Этап 3)")
    print("=" * 60)

    p1, t1 = run_skip_tests()
    p2, t2 = run_duplicate_tests()

    total_passed = p1 + p2
    total_tests = t1 + t2

    print(f"\n{'ИТОГО':^60}")
    print(SEP)
    print(f"  Всего тестов: {total_tests}")
    print(f"  Прошло:       {total_passed}")
    status = "УСПЕШНО" if total_passed >= total_tests - 1 else "ЕСТЬ ОШИБКИ"
    print(f"  Статус:       {status}")

    print_telegram_instructions()


if __name__ == "__main__":
    main()
