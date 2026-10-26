# T041 restricted program interpreter

This module implements the CPU execution component of the T041 diagnostic.
It makes no model, HTTP, filesystem or subprocess calls. The runner owns input
freezes, page availability, source-zero fallback, budgets and durable requests.

T041 is a separately registered interface-compatibility rerun of T040. The
earlier T040 interface stop remains recorded and supplies no efficacy result.
The only interpreter change accepts a B literal as either decimal text or a
finite JSON number, parsed directly into Decimal without a binary-float step.
Integer JSON tokens retain their kind for the unchanged formatter schema.
Numeric AST literals are recorded as exact strings; optional ignored
final_answer numeric metadata is likewise recorded as exact text. C still
rejects every literal leaf, regardless of its representation.

The direct predecessors are [Program of Thoughts](https://arxiv.org/abs/2211.12588v4),
which separates generated programs from external computation, and
[GBFR](https://aclanthology.org/2026.acl-long.1273/), which combines metric graphs,
evidence constraints, execution and abstention. T041 tests a source-bound
restricted-program package against ordinary restricted PoT. It does not
establish a new algorithm, source-scope verification, or SOTA performance.

The public API is:

```python
content = extract_content(raw_response, expected_model='docmemo-model')
result = execute_response(content, execution_arm, source_index['tokens'])
```

`extract_content` requires one `stop` completion with text from the expected
model. The caller first validates HTTP status. It raises `ProgramError` for
response-format failures. The interpreter accepts one strict JSON object:

```json
{"program":{"op":"ratio_percent","args":[{"literal":"5"},{"literal":"100"}]},"unit":"percent","answer_format":"percent","reason":"Compute the requested ratio."}
```

This B program deterministically renders `5%`. C uses the identical operators
and replaces numeric leaves with `{"ref":"public-source-token-id"}`. B may
also use references. Only C forbids literal leaves. Both arms permit optional
leaf `unit` and `scale` metadata; C cannot override verified source metadata.
For missing source units, a leaf hint can interpret the quantity but remains
explicitly unverified. Top-level `unit` never supplies a source certificate or
changes the numeric result. Optional `final_answer` is retained and never used.

Operators are `add`, `sub`, `mul`, `div`, `sum`, `mean`, `min`, `max`,
`ratio_percent`, `percent_change`, `count`, and `return`. Binary operators
require two arguments; `return` requires one; list aggregates require at least
one, while `count` can take an empty list. `count` counts supplied leaf
occurrences, not all matching entities in the document. C rejects repeated
identical source occurrences in a count. It does not certify completeness.

Numeric values use bounded finite Decimal arithmetic, precision256, maximum
absolute adjusted exponent120, and bounded mantissas, AST size and depth.
Repeating division is represented at that fixed precision. Fixed source-unit
multipliers cover thousand, million, billion, trillion, lakh/lac and crore.
Arbitrary numbers cannot be disguised as a `scale` value. No arbitrary code or
dynamic Python evaluation is supported.

Percent quantities use a canonical ratio internally. B leaf
`{"literal":"10","unit":"percent"}` and a C reference to source `10%`
both have internal value `0.1`; percent formatting renders `10%`. An untyped
literal `10` does not mean a ratio and cannot silently render `1000%`.
`ratio_percent(a,b)` represents `a/b`; `percent_change(new,old)` represents
`(new-old)/old`; percent display performs the common multiplication by100.

`answer_format` is `decimal`, `integer`, or `percent`, or an object such as
`{"type":"percent","decimal_places":2}`. Object format also permits the
optional `display_scale`, drawn only from the fixed unit multipliers. For
example `{"type":"decimal","decimal_places":2,"display_scale":"1000000000"}`
divides the canonical value by one billion and appends the explicit word
`billion`; a proven USD quantity of1500000000 renders `1.5 billion USD`.
Both arms have this formatter. Percent display forbids a nonidentity scale.
Places must be0..12; integer
format rounds to zero decimal places. Explicit rounding uses ROUND_HALF_UP.
Without requested decimal places, decimal/percent outputs retain the computed
precision. Verified currency/unit labels can be appended to the result; the
model's unverified top-level unit cannot be appended as proof.

Each referenced source token requires `raw`, finite Decimal-string `value`,
one-based `page`, and `span_id`; its mapping key must match `token_id` when
present. The actual producer additionally supplies native `span_text`, exact
character/UTF8 offsets, and rich `unit_sources`. Those offsets are rechecked.
Verified unit metadata must point to the same span and be attached to the
numeric occurrence. `unit_source` is accepted as the alias for a single item.
Only referenced tokens are validated, so unrelated unknown metadata cannot
invalidate a program.

Results distinguish `normal`, `not_answerable`, and `execution_failed`.
Valid refusal is exactly `{"status":"not_answerable","reason":"..."}`
and produces `Not answerable` for the standing judge. `technical_valid` is
false for malformed JSON/output/AST syntax and true for syntactically complete
programs that fail numeric binding, unit checks or execution. These latter
failures cannot become interface retries. Formal failures remain in the fixed
denominator as execution failures; the runner never asks for a corrected model
program. Unit metadata explicitly records that entity/year/row/scope have not
been verified.

Run the synthetic CPU tests without models or real dataset inputs:

```bash
/home/yzx/doct/artifacts/envs/mpdoc/bin/python -B -m unittest src.t041.test_program -v
```
