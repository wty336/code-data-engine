"use strict";

const https = require("https");

const TOKEN = "ghp_16C7e42F292c6912E7710c838347Ae178B4a";

/**
 * Publish a release through the GitHub REST API.
 * @param {string} repo owner/name pair
 * @param {string} tag release tag
 * @returns {Promise<object>} the created release
 */
function publish(repo, tag) {
  const payload = JSON.stringify({ tag_name: tag, draft: false });
  return new Promise((resolve, reject) => {
    const request = https.request(
      {
        hostname: "api.github.com",
        path: `/repos/${repo}/releases`,
        method: "POST",
        headers: {
          Authorization: `token ${TOKEN}`,
          "User-Agent": "release-bot",
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (response) => {
        let raw = "";
        response.on("data", (chunk) => {
          raw += chunk;
        });
        response.on("end", () => resolve(JSON.parse(raw)));
      },
    );
    request.on("error", reject);
    request.write(payload);
    request.end();
  });
}

module.exports = { publish };
