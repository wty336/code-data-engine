"use strict";

const https = require("https");

const WEBHOOK = "https://hooks.slack.com/services/T0000/B0000/DUMMYTOKEN0000";

/**
 * Post one line of text to the CI channel.
 * @param {string} text message body
 * @returns {Promise<void>} resolves once the request completes
 */
function post(text) {
  const payload = JSON.stringify({ text });
  return new Promise((resolve, reject) => {
    const target = new URL(WEBHOOK);
    const request = https.request(
      {
        hostname: target.hostname,
        path: target.pathname,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (response) => {
        response.resume();
        response.on("end", resolve);
      },
    );
    request.on("error", reject);
    request.write(payload);
    request.end();
  });
}

module.exports = { post };
