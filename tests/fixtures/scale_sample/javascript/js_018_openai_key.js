"use strict";

const OpenAI = require("openai");

const client = new OpenAI({
  apiKey: "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4",
});

/**
 * Ask the model for one review comment on a diff hunk.
 * @param {string} diff unified diff text
 * @returns {Promise<string>} the review comment
 */
async function review(diff) {
  const completion = await client.chat.completions.create({
    model: "gpt-4o-mini",
    temperature: 0.2,
    messages: [
      { role: "system", content: "You review code diffs tersely." },
      { role: "user", content: diff },
    ],
  });
  return completion.choices[0].message.content || "";
}

module.exports = { review };
