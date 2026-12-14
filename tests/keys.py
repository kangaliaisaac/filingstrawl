"""Throw-away signing keys and the tokens made with them."""

import httpx2
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from filingstrawl.tokens import TokenPolicy

ISSUER = "https://auth.example.test"
RESOURCE = "https://filings.example.test/mcp"
NOW = 1_800_000_000.0


type Key = rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey


def private_pem(key: Key) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


def public_pem(key: Key) -> str:
    return (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode()
    )


SIGNING = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)
POLICY = TokenPolicy(public_pem(SIGNING), ISSUER, RESOURCE, "RS256")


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
    return jwt.encode(claims, private_pem(key), algorithm=algorithm)


async def list_tools(
    client: httpx2.AsyncClient,
    token: str | None,
    extra: dict[str, str] | None = None,
) -> httpx2.Response:
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/list",
    }
    headers |= extra or {}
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
