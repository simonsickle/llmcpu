# Page checks before the first repeat

The first [launch check](first.json) found 2,956,361 of 2,956,438 file pages in memory immediately after hashing the model. The [driver](../resident.py) stopped before starting either server. No prompt was timed.

A second read of the same file checked its SHA-256 and used the same page counter. The [read record](prime.json) shows 2,956,323 pages present before that pass and all pages present after it. The subsequent [timing run](../summary.md) checked the hash again, started with every page present and later lost some pages. All its timing pairs are included.
