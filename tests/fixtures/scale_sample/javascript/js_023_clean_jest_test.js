"use strict";

const { groupBy, uniqueBy } = require("../../src/utils/collections");

describe("groupBy", () => {
  it("groups items by the derived key", () => {
    const items = [
      { kind: "a", id: 1 },
      { kind: "b", id: 2 },
      { kind: "a", id: 3 },
    ];
    const groups = groupBy(items, (item) => item.kind);
    expect(groups.size).toBe(2);
    expect(groups.get("a")).toHaveLength(2);
    expect(groups.get("b")).toHaveLength(1);
  });

  it("returns an empty map for empty input", () => {
    expect(groupBy([], (item) => item.kind).size).toBe(0);
  });
});

describe("uniqueBy", () => {
  it("keeps the first occurrence of each key", () => {
    const items = [
      { id: 1, tag: "x" },
      { id: 2, tag: "x" },
      { id: 3, tag: "y" },
    ];
    const unique = uniqueBy(items, (item) => item.tag);
    expect(unique).toEqual([
      { id: 1, tag: "x" },
      { id: 3, tag: "y" },
    ]);
  });
});
