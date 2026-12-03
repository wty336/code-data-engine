"use strict";

/**
 * A bounded least recently used cache backed by Map insertion order.
 */
class LruCache {
  /**
   * @param {number} capacity maximum number of entries
   */
  constructor(capacity) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError("capacity must be a positive integer");
    }
    this.capacity = capacity;
    this.entries = new Map();
  }

  /**
   * @param {string} key cache key
   * @returns {*} the cached value, or undefined
   */
  get(key) {
    if (!this.entries.has(key)) {
      return undefined;
    }
    const value = this.entries.get(key);
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  /**
   * @param {string} key cache key
   * @param {*} value value to store
   */
  set(key, value) {
    if (this.entries.has(key)) {
      this.entries.delete(key);
    }
    this.entries.set(key, value);
    if (this.entries.size > this.capacity) {
      const oldest = this.entries.keys().next().value;
      this.entries.delete(oldest);
    }
  }

  /** @returns {number} current entry count */
  get size() {
    return this.entries.size;
  }
}

module.exports = { LruCache };
