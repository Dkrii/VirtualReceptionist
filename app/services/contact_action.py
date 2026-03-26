from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.services.db import DatabaseService
from app.services.wa import WhatsAppService

if TYPE_CHECKING:
    from app.services.observability import RuntimeObservabilityService
    from app.services.whatsapp_retry import WhatsAppRetryQueueService


@dataclass
class ContactEmployeeRequest:
    employee_name: str
    visitor_name: str
    visitor_phone: str
    visitor_company: str | None
    visit_purpose: str
    appointment_status: str | None
    department: str | None


class ContactActionService:
    def __init__(
        self,
        *,
        company_name: str,
        wa: WhatsAppService,
        db: DatabaseService,
        retry_queue: "WhatsAppRetryQueueService | None" = None,
        observer: "RuntimeObservabilityService | None" = None,
    ) -> None:
        self.company_name = company_name
        self.wa = wa
        self.db = db
        self.retry_queue = retry_queue
        self.observer = observer

    def build_waiting_response(self, employee_name: str, department: str | None, status: str) -> str:
        dept_suffix = f" dari departemen {department}" if department else ""
        employee_ref = f"{employee_name}{dept_suffix}"

        if status == "sent":
            return (
                f"Permintaan kunjungan Anda telah berhasil kami catat dan sudah kami kirimkan kepada {employee_ref}.\n\n"
                "Informasi kedatangan Anda telah diteruskan agar beliau mengetahui bahwa Anda sedang menunggu di area lobby.\n\n"
                "Silakan menunggu dengan nyaman di area lobby.\n"
                f"{employee_name} akan segera menghubungi Anda melalui WhatsApp atau datang menemui Anda setelah menerima pemberitahuan ini.\n\n"
                "Terima kasih atas kesabaran Anda."
            )
        if status == "queued":
            return (
                f"Permintaan kunjungan Anda telah berhasil kami catat dan akan segera diteruskan kepada {employee_ref}.\n\n"
                "Informasi kedatangan Anda telah kami catat agar beliau mengetahui bahwa Anda sedang menunggu di area lobby.\n\n"
                "Silakan menunggu dengan nyaman di area lobby.\n\n"
                "Terima kasih atas kesabaran Anda."
            )
        return (
            f"Permintaan kunjungan Anda untuk bertemu {employee_ref} telah berhasil kami catat.\n\n"
            "Layanan notifikasi sedang tidak tersedia saat ini. Silakan menghubungi resepsionis agar dapat segera dibantu secara manual.\n\n"
            "Terima kasih atas kesabaran Anda."
        )

    def build_whatsapp_message(
        self,
        *,
        employee_name: str,
        visitor_name: str,
        phone: str,
        company: str | None,
        purpose: str,
        appointment: str | None,
        department: str | None,
    ) -> str:
        appointment_line = "Sudah" if appointment == "yes" else "Belum"
        company_text = company or "-"
        return (
            f"Halo {employee_name},\n\n"
            f"Ada tamu yang ingin bertemu dengan Anda di lobby {self.company_name}.\n\n"
            f"Nama Tamu : {visitor_name}\n"
            f"Nomor Telepon : {phone}\n"
            f"Perusahaan/Instansi : {company_text}\n"
            f"Keperluan : {purpose}\n"
            f"Status Janji : {appointment_line}\n"
            f"Departemen Tujuan : {department or '-'}\n\n"
            "Mohon dapat menghubungi tamu tersebut melalui WhatsApp atau menemui tamu di lobby apabila berkenan.\n\n"
            "Terima kasih."
        )

    async def handle_contact_employee(
        self,
        *,
        session_id: str,
        request: ContactEmployeeRequest,
    ) -> tuple[str, str]:
        wa_message = self.build_whatsapp_message(
            employee_name=request.employee_name,
            visitor_name=request.visitor_name,
            phone=request.visitor_phone,
            company=request.visitor_company,
            purpose=request.visit_purpose,
            appointment=request.appointment_status,
            department=request.department,
        )
        status, detail = await self.wa.notify_employee(
            visitor_name=request.visitor_name,
            employee_name=request.employee_name,
            session_id=session_id,
            message=wa_message,
        )
        await self.db.log_call(session_id, request.employee_name, status=status, detail=detail)
        visit_request = await self.db.add_visit_request(
            session_id=session_id,
            employee_name=request.employee_name,
            department=request.department,
            appointment_status=request.appointment_status,
            visitor_name=request.visitor_name,
            visitor_phone=request.visitor_phone,
            visitor_company=request.visitor_company,
            visit_purpose=request.visit_purpose,
            wa_status=status,
            wa_detail=detail,
        )
        request_id = str(visit_request.get("request_id", "")).strip()
        if status != "sent" and self.retry_queue is not None and request_id:
            await self.retry_queue.enqueue(
                request_id=request_id,
                session_id=session_id,
                employee_name=request.employee_name,
                visitor_name=request.visitor_name,
                message=wa_message,
            )
        if self.observer is not None:
            self.observer.record_action(
                session_id=session_id,
                name="contact_employee",
                status=status,
                detail=f"employee={request.employee_name}",
            )
        return self.build_waiting_response(request.employee_name, request.department, status), status
