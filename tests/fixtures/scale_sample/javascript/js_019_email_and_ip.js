"use strict";

const config = {
  operatorEmail: "j.rivera@acme-corp.io",
  metricsHost: "10.42.7.19",
  metricsPort: 9090,
  pollIntervalMs: 15000,
};

/**
 * Build the metrics scrape URL from the static configuration.
 * @returns {string} fully qualified scrape URL
 */
function scrapeUrl() {
  return `http://${config.metricsHost}:${config.metricsPort}/metrics`;
}

module.exports = { config, scrapeUrl };
