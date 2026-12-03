"use strict";

const express = require("express");

const router = express.Router();

/**
 * Validate the :id route parameter.
 * @param {string} raw identifier taken from the URL
 * @returns {number|null} parsed identifier, or null when malformed
 */
function parseId(raw) {
  if (!/^\d+$/.test(raw)) {
    return null;
  }
  return Number.parseInt(raw, 10);
}

router.get("/users/:id", async (req, res, next) => {
  const id = parseId(req.params.id);
  if (id === null) {
    res.status(400).json({ error: "id must be a positive integer" });
    return;
  }
  try {
    const user = await req.app.locals.users.findById(id);
    if (!user) {
      res.status(404).json({ error: "user not found" });
      return;
    }
    res.json({ id: user.id, name: user.name, email: user.email });
  } catch (error) {
    next(error);
  }
});

module.exports = router;
