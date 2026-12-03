"use strict";

const SAMPLE_TOKEN =
  "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk";

/**
 * Split a compact JWT into its decoded JSON header.
 * @param {string} token compact serialisation
 * @returns {object} parsed header
 */
function header(token) {
  const [encoded] = token.split(".");
  return JSON.parse(Buffer.from(encoded, "base64url").toString("utf8"));
}

module.exports = { SAMPLE_TOKEN, header };
