from collections.abc import AsyncIterator

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fakes import corpus

from filingstrawl.search import Searcher
from filingstrawl.server import build_server
from filingstrawl.tokens import JwtVerifier, TokenPolicy, auth_settings

ISSUER = "https://auth.example.test"
RESOURCE = "https://filings.example.test/mcp"
NOW = 1_800_000_000.0


type Key = rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey


def _private_pem(key: Key) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def _public_pem(key: Key) -> str:
    return (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode()
    )


SIGNING = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)
POLICY = TokenPolicy(_public_pem(SIGNING), ISSUER, RESOURCE)


def mint(key: Key = SIGNING, algorithm: str = "RS256", **overrides: object) -> str:
    claims: dict[str, object] = {
        "iss": ISSUER,
        "aud": RESOURCE,
        "exp": NOW + 600,
        "sub": "analyst-1",
        "client_id": "notebook",
        "scope": "filings:read",
    }
    claims |= overrides
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, _private_pem(key), algorithm=algorithm)


@pytest.fixture
async def http() -> AsyncIterator[httpx2.AsyncClient]:
    verifier = JwtVerifier(POLICY, lambda: NOW)
    server = build_server(
        Searcher(corpus(["annual report risk factors"])),
        token_verifier=verifier,
        auth=auth_settings(POLICY),
    )
    app = server.streamable_http_app(host="filings.example.test")
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(
            transport=transport, base_url="https://filings.example.test"
        ) as client:
            yield client


async def list_tools(client: httpx2.AsyncClient, token: str | None) -> httpx2.Response:
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/list",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        },
    }
    return await client.post("/mcp", json=body, headers=headers)


@pytest.mark.anyio
async def test_no_token_is_401_with_a_challenge_naming_the_metadata(
    http: httpx2.AsyncClient,
) -> None:
    response = await list_tools(http, None)

    assert response.status_code == 401
    challenge = response.headers["www-authenticate"]
    assert challenge.startswith("Bearer")
    assert "oauth-protected-resource" in challenge


@pytest.mark.anyio
async def test_the_resource_metadata_names_the_issuer_and_the_scope(
    http: httpx2.AsyncClient,
) -> None:
    response = await http.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    metadata = response.json()
    assert [u.rstrip("/") for u in metadata["authorization_servers"]] == [ISSUER]
    assert metadata["scopes_supported"] == ["filings:read"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "token",
    [
        mint(OTHER),
        mint(iss="https://evil.example.test"),
        mint(aud="https://other.example.test/mcp"),
        mint(exp=None),
        mint(exp=NOW - 1),
        jwt.encode({"iss": ISSUER, "aud": RESOURCE, "exp": NOW + 600}, "x" * 32),
        "not a token",
    ],
    ids=[
        "wrong key",
        "wrong issuer",
        "wrong audience",
        "no exp",
        "expired",
        "shared-secret algorithm",
        "garbage",
    ],
)
async def test_a_bad_token_is_401(http: httpx2.AsyncClient, token: str) -> None:
    assert (await list_tools(http, token)).status_code == 401


@pytest.mark.anyio
async def test_a_valid_token_without_the_scope_is_403_insufficient_scope(
    http: httpx2.AsyncClient,
) -> None:
    response = await list_tools(http, mint(scope="other:read"))

    assert response.status_code == 403
    assert 'error="insufficient_scope"' in response.headers["www-authenticate"]


@pytest.mark.anyio
async def test_a_valid_token_reaches_the_tools(http: httpx2.AsyncClient) -> None:
    response = await list_tools(http, mint())

    assert response.status_code == 200
    names = {t["name"] for t in response.json()["result"]["tools"]}
    assert names == {"search", "get_passage", "list_filings"}


@pytest.mark.anyio
async def test_an_elliptic_curve_key_is_accepted() -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    policy = TokenPolicy(_public_pem(key), ISSUER, RESOURCE)
    token = mint(key, "ES256")

    accepted = await JwtVerifier(policy, lambda: NOW).verify_token(token)

    assert accepted is not None
    assert accepted.scopes == ["filings:read"]
