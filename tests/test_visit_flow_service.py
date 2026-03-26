import asyncio

from app.models import IntentType
from app.services.visit_flow import EmployeeVisitFlowService


class FakeDatabaseService:
    def __init__(self, employees: list[dict] | None = None) -> None:
        self.employees = employees or []

    async def list_employees(self, active_only: bool = False) -> list[dict]:
        return list(self.employees)


def test_visit_flow_requests_employee_name_when_only_department_is_given() -> None:
    db = FakeDatabaseService(
        employees=[
            {"display_name": "Budi Santoso", "department": "HR"},
            {"display_name": "Sari Wulan", "department": "HR"},
        ]
    )
    service = EmployeeVisitFlowService(db=db)
    service.reset_flow("session-1", "Visitor")

    result = asyncio.run(
        service.process_input(
            session_id="session-1",
            user_text="Saya mau bertemu bagian HR",
            session_visitor_name="Visitor",
            contact_requested=True,
            extracted_employee=None,
            end_session_requested=False,
        )
    )

    assert result is not None
    assert result.intent == IntentType.REQUEST_CONTACT_EMPLOYEE
    assert "nama karyawan" in (result.response or "").lower()


def test_visit_flow_moves_to_appointment_after_confirmation() -> None:
    db = FakeDatabaseService()
    service = EmployeeVisitFlowService(db=db)
    service.reset_flow("session-2", "Visitor")
    flow = service.get_flow("session-2", "Visitor")
    flow["stage"] = "confirm_employee"
    flow["employee_name"] = "Pak Budi"

    result = asyncio.run(
        service.process_input(
            session_id="session-2",
            user_text="ya",
            session_visitor_name="Visitor",
            contact_requested=True,
            extracted_employee=None,
            end_session_requested=False,
        )
    )

    assert result is not None
    assert "janji" in (result.response or "").lower()
    assert service.get_flow("session-2", "Visitor")["stage"] == "ask_appointment"


def test_visit_flow_collects_contact_request_when_data_complete() -> None:
    db = FakeDatabaseService()
    service = EmployeeVisitFlowService(db=db)
    service.reset_flow("session-3", "Visitor")
    flow = service.get_flow("session-3", "Visitor")
    flow["stage"] = "collect_visitor_data"
    flow["employee_name"] = "Pak Budi"
    flow["appointment"] = "yes"
    flow["department"] = "HR"

    result = asyncio.run(
        service.process_input(
            session_id="session-3",
            user_text="Nama: Rina\nNomor telepon: 08123456789\nPerusahaan: PT Contoh\nTujuan: Meeting",
            session_visitor_name="Visitor",
            contact_requested=True,
            extracted_employee=None,
            end_session_requested=False,
        )
    )

    assert result is not None
    assert result.contact_request is not None
    assert result.contact_request.employee_name == "Pak Budi"
    assert result.contact_request.visitor_name == "Rina"
