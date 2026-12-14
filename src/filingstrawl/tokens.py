"""Bearer-token verification for the MCP server: what makes a token acceptable."""

from collections.abc import Callable
from dataclasses import dataclass

import jwt
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings

SCOPE = "filings:read"
ALGORITHMS = ("RS256", "ES256")  # asymmetric only: `none` and shared secrets fail


@dataclass(frozen=True)
class TokenPolicy:
    """What a token must be: signed by this key, from this issuer, for this resource."""

    public_key: str  # PEM
    issuer: str
    resource: str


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
                algorithms=list(ALGORITHMS),
                audience=self._policy.resource,
                issuer=self._policy.issuer,
                # expiry is checked below against the injected clock
                options={"require": ["exp", "iss", "aud"], "verify_exp": False},
            )
        except jwt.InvalidTokenError:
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
