import os
import requests
import socket


def get_api_url():
    """Smart API URL detection."""
    env_url = os.getenv("API_URL")
    if env_url:
        return env_url
    try:
        socket.gethostbyname('api')
        return "http://api:8000"
    except socket.gaierror:
        pass

    return "http://localhost:8000"


API_URL = get_api_url()
API_KEY = os.getenv("API_KEY", "")

HEADERS = {
    "X-API-Key": API_KEY
}

TIMEOUT = 90


def run_case(query: str, customer_id: str) -> dict:
    """
    Execute a single evaluation case via the deployed API (black-box).
    """
    response = requests.post(
        f"{API_URL}/support/chat",
        json={
            "message": query,
            "customer_id": customer_id
        },
        headers=HEADERS,
        timeout=TIMEOUT
    )

    response.raise_for_status()
    return response.json()