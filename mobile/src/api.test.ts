// Run with: node --experimental-strip-types src/api.test.ts  (no test framework needed)
// @ts-ignore -- explicit extension so Node can run this file directly
import { splitCitations } from "./api.ts";

const assert = (c: boolean, m: string) => { if (!c) throw new Error(m); };
const p = splitCitations("Landlords must give 90 days' notice [s.66(1)] and copy the RTB [TABLE 1, s.62].");
assert(p.length === 5, `expected 5 pieces, got ${p.length}`);
assert(p[1].section === "66" && p[3].section === "62", "sections parsed");
assert(splitCitations("No citation here.").length === 1, "plain text");
assert(splitCitations("[s.19B(1)(b)]")[0].section === "19B", "letter suffix");
console.log("splitCitations ok");
