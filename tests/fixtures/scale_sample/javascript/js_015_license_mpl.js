"use strict";

/**
 * Wrap an element so it fills its parent on both axes.
 * @param {HTMLElement} element target element
 */
function fillParent(element) {
  element.style.position = "absolute";
  element.style.inset = "0";
  element.style.boxSizing = "border-box";
}

module.exports = { fillParent };
