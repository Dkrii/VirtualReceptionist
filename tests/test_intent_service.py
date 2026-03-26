from app.services.intent import IntentCategory, IntentClassifierService


def test_classify_direction_and_extract_entity() -> None:
    service = IntentClassifierService()

    result = service.classify("Toilet ada di mana ya?")

    assert result.category == IntentCategory.ASK_DIRECTION
    assert "toilet" in result.entities
    assert result.primary_entity == "toilet"


def test_classify_contact_employee_with_named_person() -> None:
    service = IntentClassifierService()

    result = service.classify("Saya mau bertemu Pak Budi hari ini")

    assert result.category == IntentCategory.CONTACT_EMPLOYEE
    assert "Pak Budi" in result.entities


def test_classify_end_session_phrase() -> None:
    service = IntentClassifierService()

    result = service.classify("terima kasih")

    assert result.category == IntentCategory.END_SESSION
