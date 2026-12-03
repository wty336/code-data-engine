/**
 * Group items by a derived key while preserving insertion order.
 * @param {Array<T>} items source items
 * @param {(item: T) => string} keyOf key selector
 * @returns {Map<string, Array<T>>} grouped items
 * @template T
 */
export function groupBy(items, keyOf) {
  const groups = new Map();
  for (const item of items) {
    const key = keyOf(item);
    const bucket = groups.get(key);
    if (bucket) {
      bucket.push(item);
    } else {
      groups.set(key, [item]);
    }
  }
  return groups;
}

/**
 * Return a new array with duplicates removed by a derived key.
 * @param {Array<T>} items source items
 * @param {(item: T) => string} keyOf key selector
 * @returns {Array<T>} deduplicated items
 * @template T
 */
export function uniqueBy(items, keyOf) {
  const seen = new Set();
  const result = [];
  for (const item of items) {
    const key = keyOf(item);
    if (!seen.has(key)) {
      seen.add(key);
      result.push(item);
    }
  }
  return result;
}
