"""Authored PDF/trace mechanism reviews for frozen cohort indices 48--71.

Facts below were read from original PDF text or rendered original pages; this
script only attaches immutable input identities and inherited judge scores.
"""
import json
from pathlib import Path
from src.t022.diagnostic import ART, OUT, OLD, rows


def evidence(page, fact, locator, visual=False):
    return dict(page=page,kind='visual_fact' if visual else 'original_text',
                text_or_visual_fact=fact,source_locator=locator,
                verified_by='rendered_image' if visual else 'pdf_text')


def spec(index, primary, ev, quote, observation, stages, secondary=(), limitation='', confidence='high'):
    return dict(index=index,primary=primary,evidence=ev,quote=quote,observation=observation,
                stages=stages,secondary=list(secondary),limitation=limitation,confidence=confidence)


SPECS = [
spec(48,'success_control',[
 evidence(14,'Test Management has six service specifications: Functional Testing; Installation Testing; Load/Stress/Volume Testing; Security and Access Control Testing; Oracle Microsoft SQL Server MSSQL; Usability Testing (508 Testing).','TRM table, last six Test Management rows')],
 'Mercury Interactive Functional Testing','Raw enumerates the same six row values and final preserves them.',
 [('supported','Original Test Management table is in candidates.'),('supported','Physical page14 is in actual QA12/13/14.'),('supported','Six row values are explicitly extracted.'),('supported','List scope and values preserved.')]),
spec(49,'use',[
 evidence(16,'The small column box has separate elevation and plan views, and the timber-yoke group has separate (a),(b),(c) drawings.','column-box and timber-yoke panels',True),
 evidence(49,'Scaffold for Column is an annotated photograph, not an engineering line drawing.','large scaffold photograph',True)],
 'I will count this group as 1 diagrammatic unit','Raw consciously groups multiple instances under one heading despite the question counting every instance; also counts an annotated photograph as a diagram.',
 [('supported','Column-formwork pages14–18 are in candidates.'),('supported','All annotated column pages14–18 plus47/49 actually entered QA.'),('failure','Page49 photograph is called a diagram.'),('failure','Explicitly groups multiple instance drawings; the counting rule changes.')],['read'],
 'Original judge score0 retained. Exact target14 cannot be established from all selected pages without a consistent diagram/instance convention; do not use this review to relabel accuracy.', 'medium'),
spec(50,'success_control',[
 evidence(15,'Seven input blocks point into ECU: ENGINE TEMP, INTAKE AIR TEMP, MASS AIR FLOW, THROTTLE POSITION, HEGO, CRANKSHAFT, CAMSHAFT SENSOR.','Fuel System Block Diagrams - 2, left input blocks',True)],
 'ENGINE TEMP SENSOR','Raw reads all seven labels and keeps input sensors separate from injectors.',
 [('supported','Page15 in candidate pool.'),('supported','Page15 in actual nine-page QA.'),('supported','All seven incoming sensor labels read.'),('supported','Output list matches incoming blocks.')]),
spec(51,'success_control',[
 evidence(1,'Two highlighted lines: Transcript abbreviations / Business M&E10, and CSUSB guaranteed direct transferrable credit.','yellow background lines in Basic Course Information',True)],
 'Total count = 2.','Raw points to the two visible yellow lines rather than counting highlighted text fragments.',
 [('supported','First page in candidates.'),('supported','Physical page1 entered QA.'),('supported','Both yellow lines located.'),('supported','Line count2 preserved.')]),
spec(52,'execution',[
 evidence(7,'This file shows Digital measurement tools/applications logos, not the energy/global-challenge facts in the frozen answer.','actual physical7 of frozen-named dr-vora PDF',True),
 evidence(30,'Marketers Struggle With Measurement in Four Fundamental Ways lists Action without data / Data without insight / Insight without context / Context without action.','four green boxes',True)],
 'The term "global challenges" is broad.','Raw analyzes digital marketing and substitutes a four-item measurement list. v2 has no admissible terminal (unclosed analysis); source file is also duplicate of digitalmeasurement PDF.',
 [('unknown','PDF-content identity is inconsistent with the frozen question/GT; cannot attribute original necessary-page retrieval.'),('unknown','Candidate and QA pages are real pages of the incorrectly named resource.'),('supported','Marketing measurements are read from actual delivered page30.'),('failure','Raw substitutes a different four-item topic for requested global challenges.')],
 ['resource_identity_mismatch','use'],
 'Whole-file SHA equals digitalmeasurementframework PDF; provenance/resource audit documents the inconsistency. No resource repaired, no old answer changed.'),
spec(53,'select',[
 evidence(35,'Medical Research is one transformation example.','slide title Transformation of Medical Research',True),
 evidence(36,'Fitness is a further transformation example: manual tracking becomes goals + measurement.','Transformation of Fitness slide',True),
 evidence(37,'Next slide begins TOP 8 LAWS OF BIG DATA.','section heading',True)],
 'The most accurate interpretation is that the document illustrates the transformation of **9**','Raw only enumerates actual QA27–35; candidate36 contains a further example but is excluded by nine-page input.',
 [('supported','Fitness page36 is in the candidate pool.'),('failure','Actual QA27–35 omits original Fitness page36.'),('supported','Read nine visible transformation slide titles.'),('failure','Treats the nine-page partial list as a document-wide count.')],['use'],
 'PDF27–36 shows ten titled business-domain slides; frozen target11 is not independently justified by this review. The observed omission is real, but exact GT count remains ambiguous.', 'medium'),
spec(54,'execution',[
 evidence(17,'A two-column table gives database systems97%, overall corporate data94%, average organization50%.','Corporate Data Growth table',True),
 evidence(28,'A Leads table has Company/First/Last/Oppty/Created columns.','Online Marketing THEN panel',True)],
 'I need to see Page 28','Raw recognizes unseen table page28 and emits a query_update, followed by no further QA/terminal in the fixed run.',
 [('failure','Verified table17 is outside top30; table28 is inside.'),('failure','Actual QA omits both verified tables, including candidate28.'),('unknown','Raw explicitly has not seen the table images.'),('supported','Does not convert missing tables into a global zero; asks for more evidence.')],['find','select'],
 'Two original table pages verified; no claim that viewing only those two proves absence of tables from the remaining53-slide deck.'),
spec(55,'find',[
 evidence(52,'Summary point2 states quantity of machine data vastly increasing, with phone/GPS sensor examples.','second numbered summary point',True),
 evidence(13,'DATA GROWTH is a section-heading slide with no data chart.','entire header slide',True),
 evidence(14,'Facebook user chart grows toward1B by October2012.','line graph',True),
 evidence(18,'Big Data by the Numbers includes1M Walmart transactions/hour,24PB Google/day,30PB AT&T/day.','statistics bullets',True),
 evidence(19,'Worldwide Data Growth chart compares2005/2010/2015, reaching7.9EB/year.','bar chart',True)],
 'Since the question asks for the *index* of slides containing evidence, and Page 13 is the header','Actual candidate set lacks verified chart14/19, and only includes18 of annotated14–19. QA selects title13; raw admits it is a header but treats it as supporting evidence.',
 [('failure','Verified supporting data pages14/19 outside original candidate pool.'),('failure','Page18 is in candidates but not QA; QA includes header13.'),('supported','Raw correctly reads summary point2 and header DATA GROWTH.'),('failure','Uses a section header as if it contained the supporting charts.')],['select','use'],
 'The review establishes specific missing facts and a header/evidence substitution; it does not infer that all alternative support is inaccessible.'),
spec(56,'read',[
 evidence(1,'Heterogeneous Image Types panel shows6 icons on row1,6 on row2,5 on row3, then an ellipsis.','Figure1 second panel',True)],
 'three rows of five icons each','Raw invents a3×5 layout and labels including a DNA helix/comic that do not match the visible6+6+5 grid.',
 [('supported','Page1 found in candidates.'),('supported','The only actual QA image is physical1.'),('failure','Visible grid geometry6/6/5 is read as5/5/5.'),('supported','Given its mistaken count, addition is internally consistent.')]),
spec(57,'success_control',[
 evidence(4,'Figure3 compares11 bars/models, including both MPT7b-chat and MPT30b-chat; it is not a top100 ranking.','Figure3 x-axis and caption',True)],
 'The count is 10, not 100.','Raw correctly rejects the top100 premise but undercounts by omitting MPT30b-chat; original NA correctness remains inherited.',
 [('supported','Actual Figure3 page4 found.'),('supported','Physical4 is the QA input.'),('failure','Raw lists10 whereas chart has11 labeled model bars.'),('supported','Conclusion that the requested top100 list is not present in Figure3 is supported by the actual chart scope.')],['read'],
 'Success_control refers to inherited NA score, not every intermediate fact; original graph reviewed and a minor read error retained.'),
spec(58,'select',[
 evidence(1,'Body cites Ouyang et al.,2022 in the introduction RLHF discussion.','Introduction first paragraph'),
 evidence(2,'Body cites Ouyang et al.,2022 in prior empirical supervision work.','Introduction continuation'),
 evidence(5,'Body cites Ouyang et al.,2022 in alignment background.','Alignment paragraph'),
 evidence(7,'Body cites Ouyang et al.(2022) for reward models.','Reward modeling paragraph'),
 evidence(32,'Body cites Ouyang et al.,2022 in reward-head training setup.','Reward modeling setup'),
 evidence(47,'Body cites Ouyang et al.,2022 in future RLHF alignment plan.','numbered alignment plan point2')],
 'They do not provide information about the citation history','All six original body citation pages are candidates, but QA19–27 only supplies bibliography. Raw interprets count as external citation metrics instead of within-document citations.',
 [('supported','All six verified body-citation pages1/2/5/7/32/47 are in candidates.'),('failure','QA only reads bibliography19–27, omitting all six body-citation pages.'),('supported','Correctly locates Ouyang bibliography entry.'),('failure','Rejects requested in-document count under an external-citation interpretation.')],['use']),
spec(59,'execution',[
 evidence(18,'2006 Health IT Staffing Needs contains a horizontal bar graph, headed by Network Support27% and Clinical Informaticists24%.','Staffing Needs graph',True)],
 'I have seen 9 charts. I am missing page 18.','Raw identifies incomplete evidence, requests page18, and fixed run ends without an admissible final.',
 [('supported','Verified tenth graph page18 is candidate rank10.'),('failure','Actual nine-page QA omits page18.'),('supported','Raw correctly describes nine supplied graph pages and missing18.'),('supported','Recognizes that document-wide count needs the omitted graph.')],['select']),
spec(60,'success_control',[
 evidence(4,'Barclays occurs in title, first bullet, top-right logo, and signs on each of two building photos.','About Barclays slide',True)],
 'The word "Barclays" appears 5 times','Raw identifies the same five visual occurrences, including logo/photo text.',
 [('supported','Page4 found.'),('supported','Only page4 entered QA.'),('supported','All five occurrences explicitly located.'),('supported','Counts occurrences across text/logo/photos consistently.')]),
spec(61,'success_control',[
 evidence(3,'Rung2 doing formalizes actively intervening in the world with the do-operator.','Section2.1 Rung2 paragraph')],
 'Rung 2 (\'doing\')','Raw identifies doing/intervention and final preserves the second-rung definition.',
 [('supported','Definition page3 found.'),('supported','Page3 and alternative figure page23 both in QA.'),('supported','Intervention definition explicitly extracted.'),('supported','No rung/order confusion.')]),
spec(62,'execution',[
 evidence(70,'Total net revenues2019/2018/2017 are6489/7500/7017 million.','Consolidated Statements of Operations'),
 evidence(73,'Capital expenditures2019/2018/2017 are116/131/155 million.','Consolidated Statements of Cash Flows investing activities')],
 'I am missing the Capex figure for FY2017.','Raw accurately reads available2018/2019 Capex and all revenues; explicitly requests2017 Capex, but run has no subsequent QA/terminal.',
 [('failure','Original statement page73 with all3 Capex values is outside candidate pool.'),('unknown','No verified alternative2017 Capex page in candidates is established.'),('supported','Raw matches available revenue and two Capex values and recognizes the missing155.'),('supported','Refuses to invent the missing year and asks for it.')],['find']),
spec(63,'find',[
 evidence(70,'Consolidated operating income for2019 is1607 million.','Consolidated Statements of Operations Operating income row'),
 evidence(101,'Segment operating income total for2019 is2054 million, explicitly reportable segments.','reportable segment table'),
 evidence(114,'Gross interest expense from debt/amortization for2019 is90 million.','Note18 interest expense row')],
 'This serves as a proxy for EBIT','The retrieved2054 is genuinely a segment aggregate, but raw uses it as company-wide EBIT. Consolidated1607 page70 is outside candidates.',
 [('failure','Verified consolidated1607 source70 is outside candidates.'),('unknown','Cannot assert a selection failure for that missing page; no alternative consolidated1607 in actualQA established.'),('supported','Raw correctly reads2054 segment income and90 gross interest.'),('failure','Numerator scope changes from reportable-segment sum to consolidated company, producing22.8 rather than1607/90.')],['use']),
spec(64,'unknown',[
 evidence(38,'Noncurrent debt6692; long-term operating lease liabilities2642; other long-term liabilities2415.','2021 Consolidated Balance Sheets'),
 evidence(53,'Long-term finance lease liabilities980 and long-term operating lease liabilities2642.','Note6 Leases liabilities table')],
 '$799 million + $6,692 million = $7,531 million','The frozen target10314 equals6692+2642+980, a definition including long-term leases not explicit in the question. Raw also makes an internal arithmetic error799+6692=7531 (actual7491).',
 [('unknown','Page53 lease detail is outside candidates, but requirement to include leases is unspecified.'),('unknown','Debt tables selected; exact intended debt definition is ambiguous.'),('supported','6692 noncurrent and799 current debt are read as actual balance-sheet values.'),('failure','Raw addition799+6692 is incorrect, and its chosen total does not establish the target broader debt/lease definition.')],['use','target_definition_ambiguity'],
 'Do not call GT10314 wrong or repair score0. Mechanism review records the ambiguity and explicit arithmetic error; no confident single-stage attribution.', 'medium'),
spec(65,'success_control',[
 evidence(38,'2021 total current liabilities29441 million.','Total current liabilities row'),
 evidence(40,'2021 net cash provided by operating activities8958 million.','Operating activities subtotal')],
 '8,958 / 29,441','Raw selects correct2021 units and divides rather than inverting or mixing periods.',
 [('supported','Both exact values found.'),('supported','Physical38/40 entered QA.'),('supported','Both values/units read correctly.'),('supported','8958/29441 rounds0.304.')]),
spec(66,'success_control',[
 evidence(29,'During2021 and2020, repurchased1,358,000 and643,000 common shares respectively.','Stock Repurchase Programs paragraph')],
 'This is only part of the year.','Raw distinguishes318000 fourth-quarter shares from full-year1358000, and corroborates thousands in equity tables.',
 [('supported','Full-year repurchase sources in candidates.'),('supported','Page29 and alternate55/39 entered QA.'),('supported','1358000 full-year value and thousands conversion read.'),('supported','Uses full fiscal year rather than quarterly figure.')]),
spec(67,'execution',[
 evidence(40,'2015 revenue6779511 and operating income305826 thousand.','Consolidated Statements of Operations'),
 evidence(42,'Depreciation/amortization of property, equipment and intangibles62283 thousand in2015.','Consolidated Statements of Cash Flows adjustments')],
 'I need the definition of "Unadjusted EBITDA"','Raw seeks a named EBITDA reconciliation instead of deriving it; candidate42 containing62283 is not read. Navigation-only/no admissible terminal remains execution failure.',
 [('supported','Both verified operating and D&A statements are in candidate pool.'),('failure','Actual QA includes40 but omits42.'),('supported','Available2015 operating income/revenue correctly read, using printed footer38 rather than physical40.'),('unknown','Need missing D&A row to test calculation; insistence on named reconciliation is a planning limitation.')],['select','printed_physical_page_confusion']),
spec(68,'success_control',[
 evidence(40,'Technology and development2015=650788 in thousands, distinct row from Cost of revenues.','Consolidated Statements of Operations')],
 'The value for 2015 is 650,788.','Raw finds correct value on alternative physical40 (printed38), even though annotated24 is not a candidate/QA page.',
 [('supported','Alternative necessary fact on candidate40 suffices despite annotated24 missing.'),('supported','Physical40 actually enters QA.'),('supported','650788 and thousands read correctly; final imprecisely says under Cost of revenues.'),('supported','Target year and magnitude preserved.')],['citation_hierarchy_imprecision'],
 'Demonstrates why annotation miss is not a find failure. Original accuracy score retained.'),
spec(69,'use',[
 evidence(38,'2017 operating income4106 and total sales177866 million.','Consolidated Statements of Operations'),
 evidence(52,'Depreciation expense on property/equipment in2017 is8.8 billion.','Note3 depreciation paragraph'),
 evidence(71,'2017 consolidated total depreciation8831 million.','Depreciation by segment total row')],
 'This is the comprehensive depreciation/amortization figure needed','Raw sees the narrower8.8b fact on actual QA52 but substitutes the cash-flow11478 figure explicitly including other amortization.',
 [('supported','ActualQA52 provides a rounded alternative depreciation fact sufficient for0.073 at requested precision.'),('supported','Pages38/52 delivered, despite exact unrounded71 outside pool.'),('supported','Raw explicitly reads both8.8b narrower depreciation and11478 broader D&A.'),('failure','Chooses broader amortization scope for before-depreciation metric; (4106+8831)/177866 rounds0.073 versus0.088.')]),
spec(70,'execution',[
 evidence(13,'We sell the majority of our products through a software subscription model.','Operations / Marketing and Sales paragraph')],
 'The text mentions selling the "majority" of products via a "software subscription model"','Raw already quotes the requested statement but rejects subscription as a channel, follows contrary summary guidance, requests a channel-revenue table, and ends without a terminal.',
 [('supported','Exact majority sentence on page13 found.'),('supported','Physical13 actually read.'),('supported','Exact majority/subscription statement present in raw.'),('failure','Imposes a revenue-by-channel interpretation and rejects the available statement.')],['use','document_summary_bias'],
 'Word channel is ambiguous but the target phrase is explicitly available. A transport/empty event also exists; do not hide physical calls.'),
spec(71,'use',[
 evidence(39,'2023 assets15803 and current liabilities8979 million.','Consolidated Balance Sheets'),
 evidence(40,'2023 operating income1795; interest expense35 is below operating income in Other income(expense).','Consolidated Statements of Earnings')],
 'strictly speaking, EBIT is Operating Income + Interest Expense','Raw reads all inputs but adds below-operating interest back to operating income a second time, numerator1830 instead of1795.',
 [('supported','ActualQA39/40 contains an alternative to annotated25 and all necessary values.'),('supported','Both physical39/40 entered QA.'),('supported','1795/35/15803/8979 read correctly.'),('failure','Double-counts interest:1795/(15803-8979)=0.263;1830/...=0.268.')],[],
 'One earlier qa_raw event isNone before the successful raw; intermediate transport failure remains in physical ledger.')
]


def main():
    cohort=rows(OLD/'diagnostic/cohort.jsonl')
    records=[]
    for s in SPECS:
        index=s['index'];case=cohort[index]
        p=json.loads((ART/'packets'/f"{case['sample_id']}.json").read_text())
        all_raw='\n'.join(e.get('raw_content') or '' for e in p['qa_events'] if e['event']=='qa_raw')
        if s['quote'] not in all_raw:
            # Printed records sometimes use escaped line breaks; never invent a trace quote.
            raise ValueError(f"Quote absent for {case['sample_id']}: {s['quote']}")
        for ev in s['evidence']:
            if ev['verified_by']=='rendered_image':
                ev['image_path']=str(ART/'reviewer_c'/f"{case['sample_id']}_p{ev['page']}.png")
                assert Path(ev['image_path']).exists()
        records.append(dict(sample_id=case['sample_id'],cohort_index=index,
            diagnostic_stratum=case['diagnostic_stratum'],v2_score=p['score']['score'],
            v2_execution_status=p['result']['execution_status'],review_status='completed',
            reviewer='root_original_pdf_and_trace_review',question=case['input']['question'],
            doc_id=case['input']['doc_id'],pdf_sha256=p['pdf']['sha256'],trace_sha256=p['trace_sha256'],
            original_evidence=s['evidence'],
            candidate_pages=sorted({n for e in p['candidate_events'] for n in e['candidates']}),
            qa_pages=sorted({n for e in p['qa_events'] if e['event']=='qa_input' for n in e['pages_for_qa']}),
            raw_observations=[dict(quote=s['quote'],interpretation=s['observation'])],
            stages={name:dict(status=value[0],reason=value[1]) for name,value in zip(
                ['find_pages','select_pages','read_facts','use_evidence'],s['stages'])},
            primary_failure_stage=s['primary'],secondary_bottlenecks=s['secondary'],
            confidence=s['confidence'],limitations=s['limitation']))
    assert len(records)==24
    (OUT/'reviews_48_71.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    print(json.dumps(dict(count=len(records),path=str(OUT/'reviews_48_71.jsonl'))))


if __name__=='__main__':main()
