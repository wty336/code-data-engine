"""Routing table evaluated with structural pattern matching (PEP 634)."""


def describe_event(event: dict) -> str:
    """Map a telemetry event to a human readable routing label."""
    match event:
        case {"kind": "build", "status": "ok", "duration_s": float(seconds)}:
            return f"build finished in {seconds:.1f}s"
        case {"kind": "build", "status": "failed", "log": str(tail)}:
            return f"build failed: {tail.strip()[-80:]}"
        case {"kind": "deploy", "target": str(target), "replicas": int(count)}:
            return f"deploy {count} replica(s) to {target}"
        case {"kind": "deploy", "target": str(target)}:
            return f"deploy to {target} with the default replica count"
        case {"kind": str(unknown)}:
            return f"unhandled event kind {unknown!r}"
        case _:
            return "malformed event"


def summarise(events: list[dict]) -> dict[str, int]:
    """Count routing labels so the dashboard can render a bar chart."""
    counts: dict[str, int] = {}
    for event in events:
        label = describe_event(event)
        counts[label] = counts.get(label, 0) + 1
    return counts
