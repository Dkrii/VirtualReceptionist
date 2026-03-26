import asyncio

from app.services.whatsapp_retry import WhatsAppRetryQueueService


class FakeWhatsAppService:
    def __init__(self, responses: list[tuple[str, str]]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def notify_employee(
        self,
        *,
        visitor_name: str,
        employee_name: str,
        session_id: str,
        message: str,
    ) -> tuple[str, str]:
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return "sent", "delivered"


class FakeDatabaseService:
    def __init__(self) -> None:
        self.updated: list[dict[str, str]] = []

    async def update_visit_request_status(
        self,
        request_id: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        row = {
            "request_id": request_id,
            "wa_status": wa_status,
            "wa_detail": wa_detail,
        }
        self.updated.append(row)
        return row


def test_whatsapp_retry_queue_retries_until_sent() -> None:
    wa = FakeWhatsAppService(
        responses=[
            ("queued", "temporary outage"),
            ("sent", "delivered"),
        ]
    )
    db = FakeDatabaseService()
    queue = WhatsAppRetryQueueService(
        wa=wa,
        db=db,
        enabled=True,
        max_attempts=3,
        base_backoff_seconds=0.0,
        poll_interval_seconds=1.0,
    )

    async def runner() -> None:
        await queue.enqueue(
            request_id="request-1",
            session_id="session-1",
            employee_name="Pak Budi",
            visitor_name="Rina",
            message="Ada tamu di lobby",
        )
        await queue.run_pending_once()
        await queue.run_pending_once()

    asyncio.run(runner())

    snapshot = queue.snapshot()
    assert wa.calls == 2
    assert snapshot["pending"] == 0
    assert snapshot["total_success"] == 1
    assert db.updated[-1]["wa_status"] == "sent"
