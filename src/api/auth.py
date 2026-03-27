import os
from fastapi import Header, HTTPException


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """
    Simple API key auth.
    - If API_KEY env var is not set => auth disabled.
    - Otherwise require header: X-API-Key: <API_KEY>
    """
    api_key = os.getenv("API_KEY")  # read at request time
    if not api_key:
        return  # auth disabled
    if x_api_key != api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")