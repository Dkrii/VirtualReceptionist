from __future__ import annotations

from collections import defaultdict

from app.models import KioskState


class InvalidStateTransition(Exception):
    """Raised when state transition does not match declared state graph."""


class KioskStateMachine:
    def __init__(self) -> None:
        self._state = KioskState.BOOTING
        self._allowed = defaultdict(
            set,
            {
                KioskState.BOOTING: {KioskState.BOOTING, KioskState.IDLE},
                KioskState.IDLE: {
                    KioskState.IDLE,
                    KioskState.PROXIMITY_DETECTED,
                    KioskState.FACE_SCANNING,
                    KioskState.FACE_DETECTED,
                    KioskState.CONVERSING,
                },
                KioskState.PROXIMITY_DETECTED: {
                    KioskState.PROXIMITY_DETECTED,
                    KioskState.FACE_SCANNING,
                    KioskState.SESSION_END,
                    KioskState.IDLE,
                },
                KioskState.FACE_SCANNING: {
                    KioskState.FACE_SCANNING,
                    KioskState.GREETING,
                    KioskState.SESSION_END,
                    KioskState.IDLE,
                },
                KioskState.GREETING: {
                    KioskState.GREETING,
                    KioskState.CONVERSING,
                    KioskState.SESSION_END,
                },
                KioskState.FACE_DETECTED: {
                    KioskState.FACE_DETECTED,
                    KioskState.CONVERSING,
                    KioskState.SESSION_END,
                },
                KioskState.CONVERSING: {
                    KioskState.CONVERSING,
                    KioskState.PROCESSING_ACTION,
                    KioskState.SESSION_END,
                },
                KioskState.PROCESSING_ACTION: {
                    KioskState.PROCESSING_ACTION,
                    KioskState.CONVERSING,
                    KioskState.SESSION_END,
                },
                KioskState.SESSION_END: {KioskState.SESSION_END, KioskState.IDLE},
            },
        )

    @property
    def state(self) -> KioskState:
        return self._state

    def can_transition(self, target: KioskState) -> bool:
        return target in self._allowed[self._state]

    def transition(self, target: KioskState) -> KioskState:
        if not self.can_transition(target):
            raise InvalidStateTransition(f"invalid transition {self._state} -> {target}")
        self._state = target
        return self._state

    def force_idle(self) -> None:
        """Bypass the transition graph and force the state to IDLE.
        Use only for error recovery (e.g. /system/reset endpoint).
        """
        self._state = KioskState.IDLE

