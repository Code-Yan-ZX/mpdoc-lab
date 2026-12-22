"""Prompt variants for the typed program inducer."""

FULL_PROMPT = """You are given a question and table(s) from a document. Tables list column headers and rows with explicit row indices (r0, r1, ...).

Question: {q}

{tables}

Write a JSON program using ONE of these schemas:
- {{"op":"lookup","table":T,"column":"cN","row":"rM"}}
- {{"op":"diff","table":T,"column":"cN","row_a":"rM","row_b":"rK"}}
- {{"op":"ratio","table":T,"column":"cN","row_a":"rM","row_b":"rK"}}
- {{"op":"diff_row","table":T,"column_a":"cN","column_b":"cK","row":"rM"}}
- {{"op":"ratio_row","table":T,"column_a":"cN","column_b":"cK","row":"rM"}}
- {{"op":"sum"|"mean"|"max"|"min"|"count","table":T,"column":"cN","rows":["rM", ...]}}
- {{"op":"filter_count"|"filter_sum"|"filter_mean","table":T,"column":"cN","filters":[{{"column":"cK","op":">=","value":<number or "mean">}}]}}
- {{"op":"argmax_value"|"argmin_value","table":T,"column":"cN","return_column":"cK","filters":[...]}}
- {{"op":"argmax_row"|"argmin_row","table":T,"column":"cN","filters":[...]}}
- {{"op":"top2_ratio"|"top2_diff","table":T,"column":"cN"}}
- {{"op":"chain_join","table_a":A,"column_a":"cN","agg_a":"argmin"|"argmax","entity_column_a":"c0","table_b":B,"entity_column_b":"c0","column_b":"cK"}}

Return ONLY the JSON program, no explanation."""

COMPACT_PROMPT = """You are given a question and table(s); columns are cN, rows rM.

Question: {q}

{tables}

Return ONLY one JSON program:
- lookup: {{"op":"lookup","table":T,"column":"cN","row":"rM"}}
- diff/ratio: {{"op":"diff"|"ratio","table":T,"column":"cN","row_a":"rM","row_b":"rK"}}
- diff_row/ratio_row: {{"op":"diff_row"|"ratio_row","table":T,"column_a":"cN","column_b":"cK","row":"rM"}}
- sum/mean/max/min/count: {{"op":"sum","table":T,"column":"cN","rows":["rM", ...]}}
- filter_count/filter_sum/filter_mean: {{"op":"filter_sum","table":T,"column":"cN","filters":[{{"column":"cK","op":">=","value":10}}]}} (and "mean" as a value)
- argmax_value/argmin_value: {{"op":"argmax_value","table":T,"column":"cN","return_column":"cK","filters":[...]}}
- argmax_row/argmin_row: {{"op":"argmax_row","table":T,"column":"cN","filters":[...]}}
- top2_ratio/top2_diff: {{"op":"top2_ratio","table":T,"column":"cN"}}
- header_of: {{"op":"header_of","table":T,"row":"rM","value":X}}
- row_of_value: {{"op":"row_of_value","table":T,"column":"cN","value":X,"label_column":"c0"}}
- compare: {{"op":"compare","table":T,"column":"cN","row_a":"rM","row_b":"rK","which":"higher","label_column":"c0"}}
- chain_join: {{"op":"chain_join","table_a":A,"column_a":"cN","agg_a":"argmin","entity_column_a":"c0","table_b":B,"entity_column_b":"c0","column_b":"cK"}}"""


def get_prompt(flag):
    return COMPACT_PROMPT if flag == "compact" else FULL_PROMPT
