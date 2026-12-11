"""Bound upload requests before multipart buffering."""

from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class UploadLimitMiddleware:
    """Enforce a request cap for both fixed-length and streamed uploads."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Reject upload requests that exceed the configured byte allowance."""
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/documents"
        ):
            await self.app(scope, receive, send)
            return
        value = Headers(scope=scope).get("content-length")
        if value is not None and (
            not value.isdecimal() or int(value) > self.max_body_bytes
        ):
            await JSONResponse({"detail": "Upload request is too large"}, 413)(
                scope, receive, send
            )
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise HTTPException(413, "Upload request is too large")
            return message

        await self.app(scope, limited_receive, send)
