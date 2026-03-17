from __future__ import annotations

import httpx


class WhatsAppService:
    def __init__(self, service_url: str, required: bool = False, deferred_enabled: bool = True) -> None:
        self.service_url = service_url.rstrip("/")
        self.required = required
        self.deferred_enabled = deferred_enabled
        self.available = False

    async def health_check(self) -> tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(f"{self.service_url}/health")
                response.raise_for_status()
            self.available = True
            return True, "whatsapp service reachable"
        except Exception as exc:
            self.available = False
            return False, f"whatsapp service unreachable: {exc}"

    async def notify_employee(
        self,
        visitor_name: str,
        employee_name: str,
        session_id: str,
        message: str | None = None,
    ) -> tuple[str, str]:
        if not self.service_url:
            if self.deferred_enabled:
                return "queued", "whatsapp service url is empty; deferred to manual follow-up"
            return "failed", "whatsapp service url is empty"

        payload = {
            "session_id": session_id,
            "employee_name": employee_name,
            "message": message or f"Ada tamu di lobby atas nama {visitor_name}",
        }
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(f"{self.service_url}/notify", json=payload)
                response.raise_for_status()
            self.available = True
            return "sent", "notification sent"
        except Exception as exc:
            self.available = False
            if self.deferred_enabled:
                return "queued", f"whatsapp notify unavailable; deferred to manual follow-up: {exc}"
            return "failed", f"failed to send notification: {exc}"

