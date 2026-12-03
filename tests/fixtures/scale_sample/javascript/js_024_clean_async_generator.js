"use strict";

/**
 * Walk a paginated API until the server stops returning a cursor.
 * @param {(cursor: string|null) => Promise<{items: Array<object>, next: string|null}>} fetchPage
 * @yields {object} one page worth of items
 */
async function* paginate(fetchPage) {
  let cursor = null;
  do {
    const page = await fetchPage(cursor);
    for (const item of page.items) {
      yield item;
    }
    cursor = page.next;
  } while (cursor);
}

/**
 * Collect at most `limit` items from an async source.
 * @param {AsyncIterable<object>} source async source
 * @param {number} limit maximum number of items
 * @returns {Promise<Array<object>>} collected items
 */
async function take(source, limit) {
  const collected = [];
  for await (const item of source) {
    collected.push(item);
    if (collected.length >= limit) {
      break;
    }
  }
  return collected;
}

module.exports = { paginate, take };
