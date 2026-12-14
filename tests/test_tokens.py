from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fakes import corpus
from keys import ISSUER, NOW, OTHER, POLICY, RESOURCE, list_tools, mint, public_pem

from filingstrawl.search import Searcher
from filingstrawl.server import build_server
from filingstrawl.tokens import (
    InvalidPolicyError,
    JwtVerifier,
    TokenPolicy,
    auth_settings,
    read_policy,
)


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
    assert metadata["authorization_servers"] == [ISSUER]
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
    policy = TokenPolicy(public_pem(key), ISSUER, RESOURCE, "ES256")
    token = mint(key, "ES256")

    accepted = await JwtVerifier(policy, lambda: NOW).verify_token(token)

    assert accepted is not None
    assert accepted.scopes == ["filings:read"]


@pytest.mark.anyio
async def test_a_token_of_the_other_algorithm_family_is_refused_not_an_error() -> None:
    other = ec.generate_private_key(ec.SECP256R1())
    ec_token = mint(other, "ES256")
    rsa_token = mint()
    rsa_policy = POLICY
    ec_policy = TokenPolicy(public_pem(other), ISSUER, RESOURCE, "ES256")

    assert await JwtVerifier(rsa_policy, lambda: NOW).verify_token(ec_token) is None
    assert await JwtVerifier(ec_policy, lambda: NOW).verify_token(rsa_token) is None


def test_keys_the_library_cannot_verify_with_are_refused_at_start(
    tmp_path: Path,
) -> None:
    for key in (
        ec.generate_private_key(ec.SECP384R1()),
        rsa.generate_private_key(public_exponent=65537, key_size=1024),
    ):
        path = tmp_path / "key.pem"
        path.write_text(public_pem(key))
        with pytest.raises(InvalidPolicyError, match="P-256"):
            read_policy(path, ISSUER, RESOURCE)


def test_the_resource_url_is_written_as_a_client_sends_it(tmp_path: Path) -> None:
    path = tmp_path / "key.pem"
    path.write_text(POLICY.public_key)

    policy = read_policy(path, ISSUER, "https://Filings.Example.test:443/mcp")

    assert policy.resource == "https://filings.example.test/mcp"
    assert policy.algorithm == "RS256"


def test_the_issuer_is_kept_as_configured_because_iss_is_compared_exactly(
    tmp_path: Path,
) -> None:
    path = tmp_path / "key.pem"
    path.write_text(POLICY.public_key)

    policy = read_policy(path, "https://Auth.Example.com:443/tenant/", RESOURCE)

    assert policy.issuer == "https://Auth.Example.com:443/tenant/"
