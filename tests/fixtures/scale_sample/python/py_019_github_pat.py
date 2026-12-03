"""Thin wrapper around the GitHub REST API used by the release bot."""
import httpx

GITHUB_TOKEN = "ghp_16C7e42F292c6912E7710c838347Ae178B4a"
API_ROOT = "https://api.github.com"


def open_pull_request(repo: str, title: str, head: str, base: str) -> dict:
    """Open a pull request and return the decoded response payload."""
    payload = {"title": title, "head": head, "base": base}
    response = httpx.post(
        f"{API_ROOT}/repos/{repo}/pulls",
        json=payload,
        headers={"Authorization": f"Bearer {GITHUB_TOKEN}"},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()
