from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from app.services.db import DatabaseService
from app.services.wa import WhatsAppService

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PendingWhatsAppNotification:
    request_id: str
    session_id: str
    employee_name: str
    visitor_name: str
    message: str
    attempt_count: int = 0
    next_attempt_at: float = 0.0


class WhatsAppRetryQueueService:
    def __init__(
        self,
        *,
        wa: WhatsAppService,
        db: DatabaseService,
        enabled: bool = True,
        max_attempts: int = 4,
        base_backoff_seconds: float = 30.0,
        poll_interval_seconds: float = 5.0,
        observer=None,
    ) -> None:
        self.wa = wa
        self.db = db
        self.enabled = bool(enabled)
        self.max_attempts = max(1, int(max_attempts))
        self.base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self.poll_interval_seconds = max(0.5, float(poll_interval_seconds))
        self.observer = observer

        self._pending: dict[str, PendingWhatsAppNotification] = {}
        self._in_flight: set[str] = set()
        self._lock = asyncio.Lock()
        self._worker_task: asyncio.Task | None = None

        self._total_enqueued = 0
        self._total_processed = 0
        self._total_success = 0
        self._total_failed = 0

    async def start(self) -> None:
        if not self.enabled:
            return
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker(), name="wa-retry-queue")

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def enqueue(
        self,
        *,
        request_id: str,
        session_id: str,
        employee_name: str,
        visitor_name: str,
        message: str,
    ) -> None:
        if not self.enabled or not request_id.strip():
            return
        async with self._lock:
            existing = self._pending.get(request_id)
            if existing is None:
                self._pending[request_id] = PendingWhatsAppNotification(
                    request_id=request_id,
                    session_id=session_id,
                    employee_name=employee_name,
                    visitor_name=visitor_name,
                    message=message,
                    next_attempt_at=time.monotonic() + self.base_backoff_seconds,
                )
                self._total_enqueued += 1
            else:
                existing.message = message
                existing.employee_name = employee_name
                existing.visitor_name = visitor_name
                existing.session_id = session_id
        if self.observer is not None:
            self.observer.record_action(
                session_id=session_id,
                name="whatsapp_retry_enqueue",
                status="queued",
                detail=f"employee={employee_name}",
            )

    async def run_pending_once(self) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        async with self._lock:
            due_items = [
                item
                for request_id, item in self._pending.items()
                if request_id not in self._in_flight and item.next_attempt_at <= now
            ]
            for item in due_items:
                self._in_flight.add(item.request_id)

        for item in due_items:
            try:
                await self._process_item(item)
            finally:
                async with self._lock:
                    self._in_flight.discard(item.request_id)

    def snapshot(self) -> dict[str, int | bool]:
        return {
            "enabled": self.enabled,
            "worker_running": self._worker_task is not None and not self._worker_task.done(),
            "pending": len(self._pending),
            "in_flight": len(self._in_flight),
            "total_enqueued": self._total_enqueued,
            "total_processed": self._total_processed,
            "total_success": self._total_success,
            "total_failed": self._total_failed,
        }

    async def health_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "whatsapp retry queue disabled"
        snapshot = self.snapshot()
        if not snapshot["worker_running"]:
            return False, f"whatsapp retry queue stopped (pending={snapshot['pending']})"
        return (
            True,
            "whatsapp retry queue running "
            f"(pending={snapshot['pending']}, success={snapshot['total_success']}, failed={snapshot['total_failed']})",
        )

    async def _worker(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.poll_interval_seconds)
                await self.run_pending_once()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("wa_retry_worker_error detail=%s", exc)

    async def _process_item(self, item: PendingWhatsAppNotification) -> None:
        item.attempt_count += 1
        self._total_processed += 1
        try:
            status, detail = await self.wa.notify_employee(
                visitor_name=item.visitor_name,
                employee_name=item.employee_name,
                session_id=item.session_id,
                message=item.message,
            )
        except Exception as exc:
            status = "failed"
            detail = f"retry error: {exc}"

        if status == "sent":
            self._total_success += 1
            await self.db.update_visit_request_status(
                request_id=item.request_id,
                wa_status="sent",
                wa_detail=detail,
            )
            async with self._lock:
                self._pending.pop(item.request_id, None)
            if self.observer is not None:
                self.observer.record_action(
                    session_id=item.session_id,
                    name="whatsapp_retry",
                    status="sent",
                    detail=f"employee={item.employee_name}",
                )
            return

        if item.attempt_count >= self.max_attempts:
            self._total_failed += 1
            final_detail = f"retry exhausted after {item.attempt_count} attempt(s): {detail}"
            await self.db.update_visit_request_status(
                request_id=item.request_id,
                wa_status="failed",
                wa_detail=final_detail,
            )
            async with self._lock:
                self._pending.pop(item.request_id, None)
            if self.observer is not None:
                self.observer.record_action(
                    session_id=item.session_id,
                    name="whatsapp_retry",
                    status="failed",
                    detail=f"employee={item.employee_name}",
                )
            return

        item.next_attempt_at = time.monotonic() + (self.base_backoff_seconds * (2 ** (item.attempt_count - 1)))
        await self.db.update_visit_request_status(
            request_id=item.request_id,
            wa_status="queued",
            wa_detail=f"retry {item.attempt_count}/{self.max_attempts} pending: {detail}",
        )
        if self.observer is not None:
            self.observer.record_action(
                session_id=item.session_id,
                name="whatsapp_retry",
                status="queued",
                detail=f"employee={item.employee_name} attempt={item.attempt_count}",
            )
