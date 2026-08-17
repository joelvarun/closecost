"""Three structured output schemas used by the demo and the benchmark.

They are ordinary function calling payloads: a support ticket triage result, a
product record for a catalogue, and an incident report with nested arrays. Each
mixes required scalar fields with optional free text, which is the shape that
truncation hurts most.
"""

TICKET = {
    "type": "object",
    "required": ["ticket_id", "category", "priority", "summary", "resolved"],
    "properties": {
        "ticket_id": {"type": "integer"},
        "category": {
            "type": "string",
            "enum": ["billing", "outage", "access", "performance", "other"],
        },
        "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
        "reporter_notes": {"type": "string"},
        "diagnosis": {"type": "string"},
        "steps_taken": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
        "summary": {"type": "string"},
        "resolved": {"type": "boolean"},
    },
}

PRODUCT = {
    "type": "object",
    "required": ["sku", "title", "price", "in_stock", "category"],
    "properties": {
        "sku": {"type": "string"},
        "title": {"type": "string"},
        "description": {"type": "string"},
        "features": {"type": "array", "items": {"type": "string"}, "maxItems": 16},
        "price": {"type": "number"},
        "currency": {"type": "string", "enum": ["usd", "eur", "gbp", "inr"]},
        "in_stock": {"type": "boolean"},
        "category": {"type": "string", "enum": ["tools", "audio", "office", "home"]},
    },
}

INCIDENT = {
    "type": "object",
    "required": ["incident_id", "severity", "root_cause", "timeline", "status"],
    "properties": {
        "incident_id": {"type": "integer"},
        "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3", "sev4"]},
        "affected_services": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 10,
        },
        "narrative": {"type": "string"},
        "timeline": {
            "type": "array",
            "minItems": 1,
            "maxItems": 12,
            "items": {
                "type": "object",
                "required": ["at", "note"],
                "properties": {
                    "at": {"type": "integer"},
                    "note": {"type": "string"},
                    "actor": {"type": "string"},
                },
            },
        },
        "root_cause": {"type": "string"},
        "follow_ups": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "status": {"type": "string", "enum": ["open", "mitigated", "closed"]},
    },
}

ALL = (("ticket", TICKET), ("product", PRODUCT), ("incident", INCIDENT))
