# T104 held-out financial confirmation (pre-registered 2026-12-18)

These four questions were **not** used to design the formula library or to debug the
locator. The formula mapping below was written from the question text and the standard
statement labels before running the pipeline. They are scored with the standing judge on
V1 ground truth, same as the development questions.

| question | formula | operands | expected |
|---|---|---|---|
| Amazon FY2017 interest expense to average long-term debt | interest / avg(LTD 2017, LTD 2016) | p38 Interest expense; p40 Long-term debt | 0.052 |
| Best Buy after-tax return on average equity | net earnings / avg(equity 2023, 2022) | p40 Net earnings; p39 Total equity | 0.488 |
| Best Buy capitalization ratio | (current LTD + LTD) / (current LTD + LTD + equity) | p39 | 29.6% |
| Netflix FY2015 unadjusted EBITDA margin | (operating income + D&A) / revenue | p40 Operating income; p42 D&A; p40 Revenues | 5.4% |

No tuning after seeing the outputs; any failure is reported as a failure.