"""직위별 열람·행동 권한 매핑과 Qdrant 검색 전 필터 빌더 (시스템 설계 7.2절·8.1절).

PoC 단계에서는 정식 인증/JWT 대신 약식 직위(`X-User-Role`)로 열람 권한을 결정하며,
알 수 없는 직위는 Fail-Closed(`InvalidRoleError`)로 차단한다.
"""
from __future__ import annotations

from qdrant_client import models

ROLE_READ_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "guest": ("doc:read:public",),
    "tester": ("doc:read:public", "doc:read:internal"),
    "tech_manager_sub": (
        "doc:read:public",
        "doc:read:internal",
        "doc:read:confidential",
    ),
    "tech_manager_main": (
        "doc:read:public",
        "doc:read:internal",
        "doc:read:confidential",
    ),
    "quality_manager_sub": (
        "doc:read:public",
        "doc:read:internal",
        "doc:read:audit",
    ),
    "quality_manager_main": (
        "doc:read:public",
        "doc:read:internal",
        "doc:read:audit",
    ),
    "admin": (
        "doc:read:public",
        "doc:read:internal",
        "doc:read:confidential",
        "doc:read:audit",
    ),
}

ROLE_ACTION_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "guest": (),
    "tester": ("report:create",),
    "tech_manager_sub": ("report:create", "report:approve:tech"),
    "tech_manager_main": (
        "report:create",
        "report:approve:tech",
        "report:approve:tech_override",
    ),
    "quality_manager_sub": ("audit:review",),
    "quality_manager_main": ("audit:review", "audit:approve", "doc:publish"),
    "admin": ("doc:ingest", "user:manage"),
}


class InvalidRoleError(ValueError):
    """정의되지 않은 직위 코드가 전달되었을 때 발생한다 (Fail-Closed)."""


def resolve_role(role: str | None, *, default: str | None = None) -> str:
    """직위 문자열을 정규화하고 유효성을 검증한다.

    `role`이 `None`일 때만 `default`를 허용한다. 빈 문자열이나 알 수 없는 직위는 거부한다.
    """
    if role is None:
        if default is None:
            raise InvalidRoleError("직위(role)가 지정되지 않았습니다.")
        role = default
    normalized = role.strip().lower()
    if normalized not in ROLE_READ_PERMISSIONS:
        raise InvalidRoleError(f"알 수 없는 직위 코드입니다: {role!r}")
    return normalized


def get_read_permissions(role: str) -> tuple[str, ...]:
    """직위에 부여된 문서 열람(`doc:read:*`) 권한 목록을 반환한다."""
    normalized = resolve_role(role)
    return ROLE_READ_PERMISSIONS[normalized]


def get_action_permissions(role: str) -> tuple[str, ...]:
    """직위에 부여된 행동 권한 목록을 반환한다."""
    normalized = resolve_role(role)
    return ROLE_ACTION_PERMISSIONS[normalized]


def can_read_permission(role: str, required_permission: str) -> bool:
    """해당 직위가 특정 `required_permission`을 열람할 수 있는지 확인한다."""
    return required_permission in get_read_permissions(role)


def build_qdrant_permission_filter(
    role: str,
    *,
    current_only: bool = True,
    doc_id: str | None = None,
    doc_type: str | None = None,
    iso_clause: str | None = None,
) -> models.Filter:
    """Qdrant 검색 전에 현행 버전과 열람 권한을 강제하는 payload 필터를 생성한다.

    payload 키 이름은 `app.core.vector_store.PAYLOAD_INDEXES`와 일치시킨다.
    """
    read_permissions = list(get_read_permissions(role))
    conditions: list[models.Condition] = [
        models.FieldCondition(
            key="required_permission",
            match=models.MatchAny(any=read_permissions),
        )
    ]
    if current_only:
        conditions.append(
            models.FieldCondition(
                key="is_current",
                match=models.MatchValue(value=True),
            )
        )
    if doc_id:
        conditions.append(
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=doc_id),
            )
        )
    if doc_type:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(value=doc_type),
            )
        )
    if iso_clause:
        conditions.append(
            models.FieldCondition(
                key="iso_clause",
                match=models.MatchValue(value=iso_clause),
            )
        )
    return models.Filter(must=conditions)
