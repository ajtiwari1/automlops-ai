import pytest
from httpx import ASGITransport, AsyncClient

import main


def configure_valid_secrets(monkeypatch):
    monkeypatch.setattr(
        main.settings,
        "api_access_token",
        "0123456789abcdef" * 4,
    )
    monkeypatch.setattr(
        main.settings,
        "api_readonly_token",
        "zyxWVU9876543210" * 4,
    )
    monkeypatch.setattr(
        main.settings,
        "deployment_controller_token",
        "fedcba9876543210" * 4,
    )
    monkeypatch.setattr(main.settings, "minio_access_key", "automlops-storage")
    monkeypatch.setattr(
        main.settings,
        "minio_secret_key",
        "0123456789abcdef" * 2,
    )
    monkeypatch.setattr(
        main.settings,
        "database_url",
        "postgresql+psycopg://user:"
        + "fedcba9876543210" * 2
        + "@postgres:5432/db",
    )


def test_startup_accepts_strong_unique_secrets(monkeypatch):
    configure_valid_secrets(monkeypatch)

    main.validate_startup_secrets()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("api_access_token", "short"),
        ("api_access_token", "a" * 64),
        ("deployment_controller_token", "replace-with-a-real-secret"),
        ("minio_secret_key", "short"),
        ("database_url", "postgresql+psycopg://user:short@postgres:5432/db"),
    ],
)
def test_startup_rejects_weak_or_placeholder_secrets(monkeypatch, name, value):
    configure_valid_secrets(monkeypatch)
    monkeypatch.setattr(main.settings, name, value)

    with pytest.raises(RuntimeError):
        main.validate_startup_secrets()


def test_startup_rejects_reused_credentials(monkeypatch):
    configure_valid_secrets(monkeypatch)
    monkeypatch.setattr(
        main.settings,
        "deployment_controller_token",
        "0123456789abcdef" * 4,
    )

    with pytest.raises(RuntimeError, match="must differ"):
        main.validate_startup_secrets()


def test_startup_rejects_api_tokens_that_are_not_distinct(monkeypatch):
    configure_valid_secrets(monkeypatch)
    monkeypatch.setattr(
        main.settings,
        "api_readonly_token",
        main.settings.api_access_token,
    )

    with pytest.raises(RuntimeError, match="must be unique"):
        main.validate_startup_secrets()


@pytest.mark.asyncio
async def test_api_does_not_emit_cross_origin_access_headers():
    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/health/live",
            headers={"Origin": "https://untrusted.example"},
        )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.asyncio
async def test_api_requires_token_even_in_development(monkeypatch):
    token = "0123456789abcdef" * 4
    readonly_token = "zyxWVU9876543210" * 4
    monkeypatch.setattr(main.settings, "environment", "development")
    monkeypatch.setattr(main.settings, "api_access_token", token)
    monkeypatch.setattr(main.settings, "api_readonly_token", readonly_token)

    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        unauthorized = await client.get("/api/v1/unknown")
        authorized = await client.get(
            "/api/v1/unknown",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 404


@pytest.mark.asyncio
async def test_readonly_token_allows_reads_but_rejects_writes(monkeypatch):
    readonly_token = "0011223344556677" * 4
    monkeypatch.setattr(main.settings, "api_readonly_token", readonly_token)

    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        read_response = await client.get(
            "/api/v1/unknown",
            headers={"Authorization": f"Bearer {readonly_token}"},
        )
        write_response = await client.post(
            "/api/v1/unknown",
            headers={"Authorization": f"Bearer {readonly_token}"},
        )
        status_response = await client.get(
            "/api/v1/deployments/123/status",
            headers={"Authorization": f"Bearer {readonly_token}"},
        )

    assert read_response.status_code == 404
    assert write_response.status_code == 403
    assert status_response.status_code == 403


@pytest.mark.asyncio
async def test_readiness_and_api_documentation_require_bearer_token(monkeypatch):
    token = "0123456789abcdef" * 4
    monkeypatch.setattr(main.settings, "api_access_token", token)
    paths = ("/health/ready", "/docs", "/openapi.json", "/redoc")

    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        unauthorized = [await client.get(path) for path in paths]
        authorized_docs = await client.get(
            "/docs",
            headers={"Authorization": f"Bearer {token}"},
        )
        authorized_schema = await client.get(
            "/openapi.json",
            headers={"Authorization": f"Bearer {token}"},
        )
        public_liveness = await client.get("/health/live")

    assert [response.status_code for response in unauthorized] == [
        401,
        401,
        401,
        401,
    ]
    assert authorized_docs.status_code == 200
    assert authorized_schema.status_code == 200
    assert authorized_schema.json()["components"]["securitySchemes"][
        "BearerAuth"
    ] == {"type": "http", "scheme": "bearer"}
    assert public_liveness.status_code == 200
