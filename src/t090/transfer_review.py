"""Record the manual structure audit over the frozen original natural QA cohort."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from src.t079.cohort import digest
from src.t090.transfer_scope import OUT, save


REVIEW = {
    33: ("same_row", "Raster slide p6 places European and US median exit valuations in the same small table row. Both roles are visible locally."),
    111: ("derived", "The p27 trade attitudes and p39 sample sizes contribute distinct measures; the requested count is not a two-column lookup."),
    149: ("two_rows", "Raster slide p12 shows Recruiter A and B as separate rows sharing the Viewed column."),
    183: ("two_tables", "Math is in Table 6 p16 and computer science is in Table 9 p19. Both objects are distinct numbered tables."),
    300: ("ambiguous_group", "Table 1 p4 places Total # of Claims on one row, but each named domain describes two datasets. The question does not select two unique column identities."),
    373: ("source_mismatch", "The annotated cash-flow statement p20 has 2003 and 2002 columns. The question requests 2002 and 2001 and the stated source does not show both."),
    380: ("two_tables", "Shareholders’ funds is in the balance sheet p18 and income is in the profit-and-loss statement p19."),
    436: ("two_rows", "In Table 1 p5 SnapNTell and ViQuAE are separate dataset rows sharing the QA Pairs column."),
    439: ("same_row", "Table 8 p13 shows the first and third Wiki filtering headers and both summary row numbers locally."),
    451: ("two_tables", "Top-1 and top-5 few-shot metrics are in Tables 8 and 9 on p24–25, with different captions and table contents."),
    456: ("two_rows", "Table 2 p6 shows PaLM-2L and PaLM-2L + RAG in separate rows under TimeQA."),
    457: ("two_tables", "MMLU Chemistry is in Table 1 p5 and SituatedQA is in Table 2 p6."),
    524: ("same_row", "The raster Twitter Audience table on p15 places rural percentages under both local year headings. P19 identifies the platform from tools and supplies no numeric operand."),
    607: ("two_tables", "Raster slides p37–38 have different customer and employee tables despite the same row/category vocabulary."),
    727: ("two_rows", "Raster p16 has separate Germanwings and Lufthansa rows under the Tweets column."),
    946: ("derived", "The p9 ownership distribution uses shareholding categories; a top-three sum requires identifying three holders or groups and their separate values."),
    1008: ("derived", "Fixed-asset turnover uses revenues p70 and fixed assets p69, not two title roles on one row."),
    1010: ("derived", "Product-development expense p47 and total assets p69 are separate fields and tables."),
    1011: ("derived", "Interest coverage combines separate profit and interest measures; p70 operations and p114 note do not expose the requested ratio as one two-role row."),
    1018: ("derived", "Debt-to-EBITDA combines income, balance-sheet, cash-flow and lease-note fields across p36, p38, p40 and p53."),
    1031: ("derived", "Sales and working-capital operands are separate fields in the operations and balance sheets p40 and p43."),
    1034: ("derived", "Sales and advertising expense are separate fields; the official evidence references operations p40 and the separate disclosure p47."),
    1036: ("derived", "Sales and stockholders’ equity are on different financial statements p40 and p43."),
    1039: ("same_row", "P19 has both 2015 and 2014 headers above the same Global streaming memberships row. The reported rounded-change column is also local."),
    1041: ("derived", "Inventory turnover combines separate cost and inventory measures from income p59 and balance-sheet p61."),
    1046: ("derived", "The p61 balance sheet current-assets and current-liability totals occupy separate lines."),
    1047: ("derived", "P61 cash inputs and current liabilities are separate lines."),
    1048: ("derived", "Quick ratio inputs from p61 use different balance-sheet measures and rows."),
    1056: ("derived", "Interest expense p38 and long-term-debt balances p40 are different fields; there can also be multiple debt periods."),
    1057: ("derived", "Cash and total liabilities are separate balance-sheet rows on p40; p50 is an accounting note."),
    1058: ("derived", "Debt and EBITDA inputs are distributed across p38 operations, p56 debt and p71 property disclosures."),
    1068: ("derived", "Operating cash flow p63 and borrowing quantities p99 are separate fields."),
    1070: ("derived", "P40 has revenue and gross profit on separate lines; a change in calculated gross margins needs these two measures in the two years."),
    1075: ("derived", "Capitalization combines separate debt/equity fields of the p39 balance sheet."),
    1079: ("derived", "Gross profit p40 and total assets p39 are different source objects."),
    1084: ("source_mismatch", "Question requests AMCOR FY2020; annotated p40 belongs to the Best Buy statements."),
    1085: ("derived", "Tax expense and profit before tax are separate lines in the p40 income statement."),
}

WITNESSES = {
    33: {"physical_pages": [6], "row": "Median Exit Valuation", "roles": ["USA", "Europe"], "values_as_printed": ["$236M", "$173M"], "layout": "raster"},
    439: {"physical_pages": [13], "row": "Summary", "roles": ["1st Wiki filtering", "3rd Wiki filtering"], "values_as_printed": ["10453", "7568"], "layout": "native", "y_pt": [122.0, 351.6]},
    524: {"physical_pages": [15], "row": "Rural", "roles": ["2013", "2014"], "values_as_printed": ["11", "17"], "layout": "raster", "separate_platform_context_page": 19},
    1039: {"physical_pages": [19], "row": "Global streaming memberships", "roles": ["2015", "2014"], "values_as_printed": ["74,762", "57,391"], "layout": "native", "y_pt": [141.4, 165.9]},
}


def main():
    path = OUT / "transfer_natural_inventory.json"
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if set(REVIEW) != {row["index"] for row in inventory["rows"]}:
        raise ValueError("Frozen prefilter roster differs from manual review")
    reviewed = []
    for row in inventory["rows"]:
        index = row["index"]
        category, reason = REVIEW[index]
        record = row | {"classification": category, "source_review_note": reason,
                        "same_logical_continuation_requires_remote_role": False if category != "source_mismatch" else None}
        if index in WITNESSES:
            record["operands"] = WITNESSES[index]
        reviewed.append(record)
    result = {"inventory_sha256": digest(path), "question_population": inventory["metadata"]["questions"],
              "physically_reviewed_candidates": len(reviewed), "physically_reopened_pages": inventory["distinct_physical_pages_reopened"],
              "count_by_structure": Counter(row["classification"] for row in reviewed),
              "same_row_operand_page_kind": Counter(row["operands"]["layout"] for row in reviewed if "operands" in row),
              "verified_same_logical_continuation_requires_remote_role": sum(row["same_logical_continuation_requires_remote_role"] is True for row in reviewed),
              "ambiguous_source_count": sum(row["same_logical_continuation_requires_remote_role"] is None for row in reviewed),
              "evaluation_limits": "Question-only lexical prefilter intersected with official published page and modality labels. Manual layout review of selected original evidence pages only, not an exhaustive lower or upper bound for all unselected natural questions. No altered questions, model calls, accuracy estimates or judge labels.",
              "cases": reviewed}
    save(OUT / "transfer_natural_review.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
