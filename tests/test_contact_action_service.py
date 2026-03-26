import asyncio

from app.services.contact_action import ContactActionService, ContactEmployeeRequest


class FakeWhatsAppService:
    def __init__(self, status: str = "sent", detail: str = "ok") -> None:
        self.status = status
        self.detail = detail
        self.calls: list[dict[str, str]] = []

    async def notify_employee(
        self,
        *,
        visitor_name: str,
        employee_name: str,
        session_id: str,
        message: str,
    ) -> tuple[str, str]:
        self.calls.append(
            {
                "visitor_name": visitor_name,
                "employee_name": employee_name,
                "session_id": session_id,
                "message": message,
            }
        )
        return self.status, self.detail


class FakeDatabaseService:
    def __init__(self) -> None:
        self.call_logs: list[dict[str, str]] = []
        self.visit_requests: list[dict[str, str | None]] = []

    async def log_call(self, session_id: str, employee_name: str, status: str, detail: str) -> None:
        self.call_logs.append(
            {
                "session_id": session_id,
                "employee_name": employee_name,
                "status": status,
                "detail": detail,
            }
        )

    async def add_visit_request(
        self,
        session_id: str,
        employee_name: str,
        department: str | None,
        appointment_status: str | None,
        visitor_name: str,
        visitor_phone: str,
        visitor_company: str | None,
        visit_purpose: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        record = {
            "request_id": f"request-{len(self.visit_requests) + 1}",
            "session_id": session_id,
            "employee_name": employee_name,
            "department": department,
            "appointment_status": appointment_status,
            "visitor_name": visitor_name,
            "visitor_phone": visitor_phone,
            "visitor_company": visitor_company,
            "visit_purpose": visit_purpose,
            "wa_status": wa_status,
            "wa_detail": wa_detail,
        }
        self.visit_requests.append(record)
        return record


class FakeRetryQueue:
    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    async def enqueue(
        self,
        *,
        request_id: str,
        session_id: str,
        employee_name: str,
        visitor_name: str,
        message: str,
    ) -> None:
        self.items.append(
            {
                "request_id": request_id,
                "session_id": session_id,
                "employee_name": employee_name,
                "visitor_name": visitor_name,
                "message": message,
            }
        )


def test_handle_contact_employee_logs_and_builds_response() -> None:
    db = FakeDatabaseService()
    wa = FakeWhatsAppService(status="sent", detail="delivered")
    service = ContactActionService(
        company_name="PT AKEBONO BRAKE ASTRA INDONESIA",
        wa=wa,
        db=db,
    )

    response, status = asyncio.run(
        service.handle_contact_employee(
            session_id="session-1",
            request=ContactEmployeeRequest(
                employee_name="Pak Budi",
                visitor_name="Rina",
                visitor_phone="08123456789",
                visitor_company="PT Contoh",
                visit_purpose="Meeting",
                appointment_status="yes",
                department="HR",
            ),
        )
    )

    assert status == "sent"
    assert "Pak Budi" in response
    assert wa.calls and "Rina" in wa.calls[0]["message"]
    assert db.call_logs and db.call_logs[0]["employee_name"] == "Pak Budi"
    assert db.visit_requests and db.visit_requests[0]["visitor_name"] == "Rina"


def test_handle_contact_employee_enqueues_retry_when_whatsapp_is_queued() -> None:
    db = FakeDatabaseService()
    wa = FakeWhatsAppService(status="queued", detail="service unavailable")
    retry_queue = FakeRetryQueue()
    service = ContactActionService(
        company_name="PT AKEBONO BRAKE ASTRA INDONESIA",
        wa=wa,
        db=db,
        retry_queue=retry_queue,
    )

    response, status = asyncio.run(
        service.handle_contact_employee(
            session_id="session-2",
            request=ContactEmployeeRequest(
                employee_name="Bu Sinta",
                visitor_name="Andi",
                visitor_phone="0811111111",
                visitor_company="PT Contoh 2",
                visit_purpose="Kunjungan",
                appointment_status="no",
                department="Finance",
            ),
        )
    )

    assert status == "queued"
    assert "akan segera diteruskan" in response
    assert retry_queue.items and retry_queue.items[0]["employee_name"] == "Bu Sinta"
