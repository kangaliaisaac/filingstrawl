"""Bearer-token verification for the MCP server: what makes a token acceptable."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import jwt
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings

SCOPE = "filings:read"
LOOPBACK = ("localhost", "127.0.0.1", "::1")
MIN_RSA_BITS = 2048  # asymmetric only: `none` and shared secrets are never accepted


@dataclass(frozen=True)
class TokenPolicy:
    """What a token must be: signed by this key, from this issuer, for this resource."""

    public_key: str  # PEM
    issuer: str
    resource: str
    algorithm: str  # the one the key allows: RS256 for RSA, ES256 for P-256


class InvalidPolicyError(ValueError):
    """The issuer, the resource URL or the key cannot be used; the message says why."""


def read_policy(key_file: Path, issuer: str, resource: str) -> TokenPolicy:
    """The policy for these settings, or `InvalidPolicyError`."""
    _check_url("issuer", issuer)
    _check_url("resource", resource)
    resource = _normalised(resource)  # Host and Origin are compared as strings
    try:
        pem = key_file.read_text()
        key = load_pem_public_key(pem.encode())
    except (OSError, ValueError) as error:
        msg = f"{key_file} is not a readable PEM public key: {error}"
        raise InvalidPolicyError(msg) from error
    if isinstance(key, rsa.RSAPublicKey) and key.key_size >= MIN_RSA_BITS:
        return TokenPolicy(pem, issuer, resource, "RS256")
    if isinstance(key, ec.EllipticCurvePublicKey) and _is_p256(key):
        return TokenPolicy(pem, issuer, resource, "ES256")
    msg = f"{key_file} must hold an RSA key of {MIN_RSA_BITS}+ bits or a P-256 key"
    raise InvalidPolicyError(msg)


def _check_url(name: str, url: str) -> None:
    """Raises `InvalidPolicyError` if the URL cannot serve as `name`: an http(s) URL
    with a host and a usable port, in clear text only on loopback, since a bearer
    token travels with it."""
    parts = urlsplit(url)
    try:
        parts.port  # noqa: B018 - reading it raises on a bad port
    except ValueError as error:
        msg = f"the {name} has a bad port: {url!r}"
        raise InvalidPolicyError(msg) from error
    if parts.scheme not in ("http", "https") or not parts.hostname:
        msg = f"the {name} must be an http(s) URL with a host, not {url!r}"
        raise InvalidPolicyError(msg)
    if parts.scheme == "http" and parts.hostname not in LOOPBACK:
        msg = f"the {name} must be https unless it is on loopback, not {url!r}"
        raise InvalidPolicyError(msg)


def _is_p256(key: ec.EllipticCurvePublicKey) -> bool:
    return isinstance(key.curve, ec.SECP256R1)


def _normalised(url: str) -> str:
    """The URL with a lower-case host and no default port, as a client sends it in
    `Host`, so the server's exact-string Host and Origin checks agree with it."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    default = {"http": 80, "https": 443}[parts.scheme]
    port = "" if parts.port in (None, default) else f":{parts.port}"
    return f"{parts.scheme}://{host}{port}{parts.path}"


def auth_settings(policy: TokenPolicy) -> AuthSettings:
    """The SDK's settings: the issuer to advertise, and the scope every call needs.
    Audience is checked by `JwtVerifier`, so the SDK's own resource check is off."""
    return AuthSettings(
        issuer_url=policy.issuer,  # type: ignore[arg-type]  # pydantic parses the str
        resource_server_url=policy.resource,  # type: ignore[arg-type]
        required_scopes=[SCOPE],
        validate_token_resource=False,
    )


class JwtVerifier:
    """Accepts a signed JWT access token that passes the policy; the clock is passed
    in so a test needs no sleeping."""

    def __init__(self, policy: TokenPolicy, now: Callable[[], float]) -> None:
        self._policy = policy
        self._now = now

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            claims = jwt.decode(
                token,
                self._policy.public_key,
                algorithms=[self._policy.algorithm],
                audience=self._policy.resource,
                issuer=self._policy.issuer,
                # expiry is checked below against the injected clock
                options={"require": ["exp", "iss", "aud"], "verify_exp": False},
            )
        except jwt.PyJWTError:
            return None
        expires = claims["exp"]
        if not isinstance(expires, int | float) or expires <= self._now():
            return None
        return AccessToken(
            token=token,
            client_id=str(claims.get("client_id") or claims.get("sub") or "unknown"),
            scopes=str(claims.get("scope", "")).split(),
            expires_at=int(expires),
            resource=self._policy.resource,
            subject=claims.get("sub"),
        )
