from __future__ import annotations

import re
from dataclasses import dataclass

from app.models import IntentType
from app.services.contact_action import ContactEmployeeRequest
from app.services.db import DatabaseService


@dataclass
class VisitFlowResult:
    response: str | None
    intent: IntentType
    target_employee: str | None = None
    action_status: str | None = None
    end_session: bool = False
    goodbye_text: str | None = None
    contact_request: ContactEmployeeRequest | None = None


class EmployeeVisitFlowService:
    def __init__(self, *, db: DatabaseService) -> None:
        self.db = db
        self._visit_flows: dict[str, dict[str, str | None]] = {}

    def reset_flow(self, session_id: str, visitor_name: str) -> None:
        self._visit_flows[session_id] = {
            "stage": "idle",
            "employee_name": None,
            "department": None,
            "appointment": None,
            "visitor_name": None
            if visitor_name.strip().lower() in {"visitor", "guest", "tamu", "unknown"}
            else visitor_name,
            "phone": None,
            "company": None,
            "purpose": None,
        }

    def get_flow(self, session_id: str, visitor_name: str) -> dict[str, str | None]:
        if session_id not in self._visit_flows:
            self.reset_flow(session_id, visitor_name)
        return self._visit_flows[session_id]

    def clear_flow(self, session_id: str) -> None:
        self._visit_flows.pop(session_id, None)

    def mark_waiting_employee_response(self, session_id: str) -> None:
        flow = self._visit_flows.get(session_id)
        if flow is not None:
            flow["stage"] = "waiting_employee_response"

    @staticmethod
    def is_yes_text(text: str) -> bool:
        lowered = text.lower().strip()
        yes_terms = {"ya", "iya", "y", "betul", "benar", "setuju", "yes", "ok", "oke", "sudah", "udah"}
        return lowered in yes_terms or any(
            marker in lowered for marker in ("ya benar", "iya benar", "betul", "benar")
        )

    @staticmethod
    def is_no_text(text: str) -> bool:
        lowered = text.lower().strip()
        no_terms = {"tidak", "enggak", "nggak", "ga", "gak", "belum", "no", "n"}
        return lowered in no_terms or any(
            marker in lowered for marker in ("tidak", "enggak", "nggak", "ga ", " gak")
        )

    @staticmethod
    def extract_department(text: str) -> str | None:
        patterns = (
            r"(?:departemen|department|divisi|bagian)\s+([a-zA-Z][a-zA-Z\s&/-]{1,40})",
            r"\b(hrd?|finance|keuangan|it|hse|qc|qa|produksi|logistik|purchasing|marketing|engineering)\b",
        )
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if not match:
                continue
            department = re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
            if department.lower() in {"sana", "sini", "situ", "lobby"}:
                return None
            if not department:
                return None
            compact = department.replace(" ", "")
            if compact.isalpha() and len(compact) <= 3:
                return department.upper()
            return department.title()
        return None

    @staticmethod
    def extract_visitor_data(text: str) -> dict[str, str]:
        lowered = text.lower()
        parsed: dict[str, str] = {}

        if "nama" in lowered:
            match = re.search(r"nama\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if match:
                parsed["visitor_name"] = match.group(1).strip()

        if any(k in lowered for k in ("nomor", "telepon", "hp", "whatsapp", "wa")):
            match = re.search(
                r"(?:nomor\s*(?:telepon|hp)?|no\.?\s*(?:telepon|hp)?|whatsapp|wa)\s*[:\-]\s*([+\d][\d\s\-]{7,20})",
                text,
                re.IGNORECASE,
            )
            if match:
                parsed["phone"] = re.sub(r"\s+", "", match.group(1).strip())

        if any(k in lowered for k in ("perusahaan", "instansi")):
            match = re.search(r"(?:perusahaan|instansi)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if match:
                parsed["company"] = match.group(1).strip()

        if any(k in lowered for k in ("keperluan", "tujuan")):
            match = re.search(r"(?:keperluan|tujuan)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if match:
                parsed["purpose"] = match.group(1).strip()

        if len(parsed) < 3:
            parts = [p.strip() for p in re.split(r"[\n,;]+", text) if p.strip()]
            if len(parts) >= 4 and "visitor_name" not in parsed and "phone" not in parsed:
                parsed.setdefault("visitor_name", parts[0])
                maybe_phone = re.sub(r"\s+", "", parts[1])
                if re.search(r"\d{8,}", maybe_phone):
                    parsed.setdefault("phone", maybe_phone)
                    parsed.setdefault("company", parts[2])
                    parsed.setdefault("purpose", ", ".join(parts[3:]))

        cleaned: dict[str, str] = {}
        for key, value in parsed.items():
            compact = value.strip()
            if compact:
                cleaned[key] = compact
        return cleaned

    @staticmethod
    def normalize_person_name(name: str) -> str:
        normalized = (name or "").strip().lower()
        normalized = re.sub(r"^(bapak|pak|ibu|bu|mas|mbak)\s+", "", normalized)
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    @staticmethod
    def extract_plain_employee_hint(text: str) -> str | None:
        patterns = (
            r"(?:bertemu|ketemu|temui|hubungi|panggil)\s+([a-zA-Z][a-zA-Z\s]{1,40})",
            r"(?:dengan|sama)\s+([a-zA-Z][a-zA-Z\s]{1,40})",
        )
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                candidate = re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
                candidate = re.sub(
                    r"\b(dari|bagian|departemen|divisi)\b.*$",
                    "",
                    candidate,
                    flags=re.IGNORECASE,
                ).strip()
                if candidate and len(candidate) >= 2:
                    return candidate.title()
        return None

    async def suggest_employee_from_directory(
        self,
        *,
        user_text: str,
        extracted_employee: str | None,
        department: str | None,
    ) -> tuple[str | None, str | None, list[str]]:
        employees = await self.db.list_employees(active_only=True)
        if not employees:
            return extracted_employee, department, []

        matched_department = department
        if department:
            dept_l = department.lower().strip()
            for item in employees:
                emp_dept = str(item.get("department", "")).strip()
                emp_dept_l = emp_dept.lower()
                if dept_l == emp_dept_l or dept_l in emp_dept_l or emp_dept_l in dept_l:
                    matched_department = emp_dept
                    break

        candidates = employees
        if matched_department:
            dept_l = matched_department.lower().strip()
            dept_filtered = [
                item
                for item in employees
                if dept_l in str(item.get("department", "")).lower()
                or str(item.get("department", "")).lower() in dept_l
            ]
            if dept_filtered:
                candidates = dept_filtered

        name_hint = extracted_employee or self.extract_plain_employee_hint(user_text)
        if not name_hint:
            if len(candidates) == 1:
                employee_name = str(candidates[0].get("display_name", "")).strip()
                if employee_name:
                    return employee_name, matched_department, []
            suggestions = [
                str(item.get("display_name", "")).strip()
                for item in candidates[:3]
                if str(item.get("display_name", "")).strip()
            ]
            return extracted_employee, matched_department, suggestions

        name_hint_n = self.normalize_person_name(name_hint)
        if not name_hint_n:
            suggestions = [
                str(item.get("display_name", "")).strip()
                for item in candidates[:3]
                if str(item.get("display_name", "")).strip()
            ]
            return extracted_employee, matched_department, suggestions

        best_name: str | None = None
        best_score = 0.0
        for item in candidates:
            display_name = str(item.get("display_name", "")).strip()
            normalized_display = self.normalize_person_name(display_name)
            if not normalized_display:
                continue
            score = 0.0
            if name_hint_n == normalized_display:
                score = 1.0
            elif name_hint_n in normalized_display or normalized_display in name_hint_n:
                score = 0.9
            else:
                hint_tokens = set(name_hint_n.split())
                disp_tokens = set(normalized_display.split())
                if hint_tokens and disp_tokens:
                    overlap = len(hint_tokens & disp_tokens)
                    if overlap > 0:
                        score = 0.65 + min(0.25, overlap * 0.1)
            if score > best_score:
                best_score = score
                best_name = display_name

        suggestions = [
            str(item.get("display_name", "")).strip()
            for item in candidates[:3]
            if str(item.get("display_name", "")).strip()
        ]
        if best_name and best_score >= 0.65:
            return best_name, matched_department, suggestions
        return extracted_employee, matched_department, suggestions

    async def process_input(
        self,
        *,
        session_id: str,
        user_text: str,
        session_visitor_name: str,
        contact_requested: bool,
        extracted_employee: str | None,
        end_session_requested: bool,
    ) -> VisitFlowResult | None:
        flow = self.get_flow(session_id, session_visitor_name)
        stage = (flow.get("stage") or "idle").strip()
        employee = flow.get("employee_name")

        if stage == "waiting_employee_response":
            if self.is_yes_text(user_text):
                flow["stage"] = "idle"
                return VisitFlowResult(
                    response="Baik, silakan sampaikan kebutuhan Anda berikutnya.",
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )
            if self.is_no_text(user_text) or end_session_requested:
                goodbye_text = (
                    "Baik, informasi kunjungan Anda sudah diteruskan ke karyawan yang dituju. "
                    "Silakan menunggu di area lobby. Terima kasih."
                )
                return VisitFlowResult(
                    response=goodbye_text,
                    intent=IntentType.END_SESSION,
                    end_session=True,
                    goodbye_text=goodbye_text,
                )
            return VisitFlowResult(
                response=(
                    "Informasi kunjungan Anda sudah kami teruskan ke karyawan tujuan melalui WhatsApp. "
                    "Silakan menunggu di area lobby."
                ),
                intent=IntentType.REQUEST_GENERAL_INFO,
            )

        if stage == "offer_more_help":
            if self.is_no_text(user_text):
                goodbye_text = (
                    "Baik, terima kasih telah menggunakan layanan Virtual Receptionist PT Akebono Brake Astra Indonesia.\n\n"
                    "Semoga kunjungan Anda berjalan dengan lancar. Selamat menunggu di area lobby."
                )
                return VisitFlowResult(
                    response=goodbye_text,
                    intent=IntentType.END_SESSION,
                    end_session=True,
                    goodbye_text=goodbye_text,
                )
            if self.is_yes_text(user_text):
                flow["stage"] = "idle"
                return VisitFlowResult(
                    response="Baik, silakan sampaikan kebutuhan Anda berikutnya.",
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )
            return VisitFlowResult(
                response="Apakah ada hal lain yang dapat saya bantu? Jika tidak ada, silakan jawab 'tidak'.",
                intent=IntentType.REQUEST_GENERAL_INFO,
            )

        if stage == "idle" and not contact_requested:
            return None

        extracted_department = self.extract_department(user_text)
        if extracted_department:
            flow["department"] = extracted_department
        resolved_employee, resolved_department, suggestions = await self.suggest_employee_from_directory(
            user_text=user_text,
            extracted_employee=extracted_employee,
            department=flow.get("department"),
        )
        if resolved_department:
            flow["department"] = resolved_department

        if stage == "idle":
            if resolved_employee:
                flow["employee_name"] = resolved_employee
                flow["stage"] = "confirm_employee"
                response = (
                    f"Baik, Anda ingin bertemu dengan {resolved_employee}"
                    + (
                        f" dari departemen {flow['department']}, apakah benar?"
                        if flow.get("department")
                        else ", apakah benar?"
                    )
                )
                return VisitFlowResult(
                    response=response,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=resolved_employee,
                )

            flow["stage"] = "ask_employee_name"
            if flow.get("department"):
                if suggestions:
                    response = (
                        "Baik, apakah Anda mengetahui nama karyawan yang ingin Anda temui di departemen tersebut? "
                        f"Contoh yang tersedia: {', '.join(suggestions)}."
                    )
                else:
                    response = "Baik, apakah Anda mengetahui nama karyawan yang ingin Anda temui di departemen tersebut?"
            else:
                response = "Baik, silakan sebutkan nama karyawan atau departemen yang ingin Anda temui."
            return VisitFlowResult(
                response=response,
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
            )

        if stage == "ask_employee_name":
            if resolved_employee:
                flow["employee_name"] = resolved_employee
                flow["stage"] = "confirm_employee"
                response = (
                    f"Baik, Anda ingin bertemu dengan {resolved_employee}"
                    + (
                        f" dari departemen {flow['department']}, apakah benar?"
                        if flow.get("department")
                        else ", apakah benar?"
                    )
                )
                return VisitFlowResult(
                    response=response,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=resolved_employee,
                )

            response = "Baik, mohon sebutkan nama karyawan yang ingin Anda temui agar saya bisa melanjutkan proses."
            if flow.get("department") and suggestions:
                response += f" Contoh yang tersedia: {', '.join(suggestions)}."
            return VisitFlowResult(
                response=response,
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
            )

        if stage == "confirm_employee":
            if self.is_yes_text(user_text):
                flow["stage"] = "ask_appointment"
                return VisitFlowResult(
                    response=f"Apakah Anda sudah memiliki janji sebelumnya dengan {employee or 'karyawan tersebut'}?",
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=employee,
                )
            if self.is_no_text(user_text):
                flow["stage"] = "ask_employee_name"
                flow["employee_name"] = None
                return VisitFlowResult(
                    response="Baik, silakan sebutkan kembali nama karyawan yang ingin Anda temui.",
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                )
            return VisitFlowResult(
                response="Mohon konfirmasi dengan jawaban 'ya' atau 'tidak'.",
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee,
            )

        if stage == "ask_appointment":
            lowered = user_text.lower().strip()
            if self.is_yes_text(user_text):
                flow["appointment"] = "yes"
            elif any(token in lowered for token in ("belum", "tidak", "enggak", "nggak", "ga")):
                flow["appointment"] = "no"
            else:
                return VisitFlowResult(
                    response="Mohon jawab 'ya' jika sudah memiliki janji, atau 'belum' jika belum ada janji.",
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=employee,
                )

            flow["stage"] = "collect_visitor_data"
            return VisitFlowResult(
                response=(
                    f"Baik, sebelum saya menghubungi {employee or 'karyawan tujuan'}, saya memerlukan beberapa informasi dari Anda.\n\n"
                    "Mohon mengisi data berikut:\n"
                    "- Nama Anda\n"
                    "- Nomor telepon\n"
                    "- Perusahaan atau instansi (jika ada)\n"
                    "- Tujuan atau keperluan bertemu"
                ),
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee,
            )

        if stage == "collect_visitor_data":
            updates = self.extract_visitor_data(user_text)
            for key, value in updates.items():
                flow[key] = value

            missing_fields: list[str] = []
            if not flow.get("visitor_name"):
                missing_fields.append("Nama Anda")
            phone = flow.get("phone")
            if not phone or not re.search(r"\d{8,}", phone):
                missing_fields.append("Nomor telepon")
            if not flow.get("purpose"):
                missing_fields.append("Tujuan atau keperluan bertemu")

            if missing_fields:
                prompt = "Data belum lengkap. Mohon lengkapi:\n" + "\n".join(f"- {item}" for item in missing_fields)
                return VisitFlowResult(
                    response=prompt,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=employee,
                )

            employee_name = flow.get("employee_name") or "pegawai terkait"
            visitor_name = flow.get("visitor_name") or session_visitor_name
            return VisitFlowResult(
                response=None,
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee_name,
                contact_request=ContactEmployeeRequest(
                    employee_name=employee_name,
                    visitor_name=visitor_name,
                    visitor_phone=flow.get("phone") or "-",
                    visitor_company=flow.get("company"),
                    visit_purpose=flow.get("purpose") or "Konsultasi",
                    appointment_status=flow.get("appointment"),
                    department=flow.get("department"),
                ),
            )

        return None
