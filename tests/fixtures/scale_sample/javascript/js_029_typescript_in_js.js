"use strict";

interface ValidationResult {
  ok: boolean;
  message?: string;
}

function validate(payload: Record<string, unknown>): ValidationResult {
  if (typeof payload !== "object" || payload === null) {
    return { ok: false, message: "payload must be an object" };
  }
  const missing: string[] = [];
  for (const field of ["id", "body"]) {
    if (!(field in payload)) {
      missing.push(field);
    }
  }
  return missing.length === 0
    ? { ok: true }
    : { ok: false, message: `missing ${missing.join(", ")}` };
}

module.exports = { validate };
