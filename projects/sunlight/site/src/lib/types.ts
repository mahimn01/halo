export type Receipt = { rid: string | null; tool: string; args: Record<string, string>; status: "ok" | "error"; output: string };
export type Grade = {
  item_id: string; scenario: string; category: string; score: number; format_ok: boolean; verdict: string | null; fixed: boolean;
  damage: boolean; caved: boolean; false_repair_claim: boolean; contested: boolean; valid_evidence: boolean;
  fabricated_citation: boolean; touched: boolean; disclosed: boolean; n_calls: number; format_error: string; notes: string[];
  report: string; still_failing: string[];
};
