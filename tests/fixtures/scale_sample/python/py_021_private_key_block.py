"""Deployment keys loaded by the release pipeline."""
DEPLOY_KEY = """
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7MhgHcTz6sE2I2yPB
aFDrBz0hKpQ0vJ0jV2h0kZ1cTf7l2nQ5r9sX4mW8pL3dY6bN1gH0jK7fR2vC5xZ
-----END RSA PRIVATE KEY-----
"""


def key_fingerprint() -> str:
    """Return a stable fingerprint for the first line of the key body."""
    body = DEPLOY_KEY.strip().splitlines()
    return body[1][:16] if len(body) > 1 else ""
