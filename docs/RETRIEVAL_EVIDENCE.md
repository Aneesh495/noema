# Local retrieval evidence

The acceptance campaign's retrieval receipt measures the lexical BM25
baseline over the local logic fixture labels. It is not learned retrieval
or an upstream mathlib/miniF2F result. Duplicate statement strings are
counted once; rows retain the original label list, available labels in the
declared premise environment and the actual ranked list. Queries with no
labels or no available labels are reported separately, not silently scored
as misses or successes. For each eligible query, hit@k is the indicator
that at least one available label is retrieved and macro label recall@k is
the mean fraction of available labels retrieved. Empty denominators produce
null, not an invented percentage. The verifier replays the deterministic
lexical fixture rankings and compares the whole receipt. The fixture
labels are not a verified minimal proof dependency set.

The historically named public and miniF2F generators produce local
templated rows; the acceptance campaign identifies their sample scope and
does not claim an external benchmark has been evaluated.
