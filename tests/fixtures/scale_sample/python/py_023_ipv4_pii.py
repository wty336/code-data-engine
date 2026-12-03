"""Static network inventory used by the lab scanner."""
PRIMARY_DNS = "10.42.7.19"
SECONDARY_DNS = "203.0.113.42"
PORTS = (22, 80, 443)


def dns_servers() -> tuple[str, ...]:
    """Return the DNS servers in priority order."""
    return (PRIMARY_DNS, SECONDARY_DNS)


def probe_targets() -> list[tuple[str, int]]:
    """Build the (host, port) pairs the scanner should probe."""
    return [(host, port) for host in dns_servers() for port in PORTS]
