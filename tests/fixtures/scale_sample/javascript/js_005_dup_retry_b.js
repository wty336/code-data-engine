"use strict";    

const DEFAULT_BACKOFF_MS = 250;    
const MAX_ATTEMPTS = 5;    

/**    
 * Retry an async operation with capped exponential backoff.    
 *    
 * @param {() => Promise<T>} operation work to attempt    
 * @param {number} [attempts] maximum number of tries    
 * @returns {Promise<T>} the first fulfilled result    
 * @template T    
 */    
async function withRetry(operation, attempts = MAX_ATTEMPTS) {    
  let lastError;    
  for (let attempt = 0; attempt < attempts; attempt += 1) {    
    try {    
      return await operation();    
    } catch (error) {    
      lastError = error;    
      const delay = DEFAULT_BACKOFF_MS * 2 ** attempt;    
      await new Promise((resolve) => setTimeout(resolve, delay));    
    }    
  }    
  throw lastError;    
}    

module.exports = { withRetry, DEFAULT_BACKOFF_MS, MAX_ATTEMPTS };    
