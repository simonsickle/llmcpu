# Did the answers match the directory?

## Grouped questions

In the [interleaved Qwen comparison](prefix-blocks/dense/window/summary.md), grouping changed which requests ran first. It left every answer, stop reason and vocabulary score unchanged. A separate [field check](check_fields.py) compares each answer with the requested column of the named row in the text sent to the model. It requires a natural stop and an exact match, including spaces and punctuation.

| Row | Field | Requested value | Qwen2.5 1.5B | Qwen3 4B |
| --- | --- | --- | --- | --- |
| Amina West | City | Paris | Paris | Paris |
| Clara South | Team | Cedar | Cedar | Cedar |
| Vera North | Desk | R257 | R257 | R257 |
| Jacob West | City | Denver | Denver | Denver |
| Fatima South | Desk | R145 | R257 | R145 |
| Willem North | Team | Willow | R264 | Willow |
| Ingrid West | City | Dallas | Ingrid West's city is Dallas. | Dallas |
| Bruno South | Team | Birch | Birch | Birch |

At 2,048 positions Qwen2.5 returned **5 of 8** exact fields and Qwen3 returned **8 of 8**. Qwen2.5 gave the right city for Ingrid in a sentence, quoted Vera's desk for Fatima and returned Willem's desk instead of his team. At 4,096 positions a separate queue asked about Amina, Vera, Jacob and Willem. The exact counts were **3 of 4** and **4 of 4**. These four questions overlap the first eight.

The [directory generator](prefix-blocks/window/scores/questions.py) gives each branch a copy of the same 24 entries. The exercise tests retrieval of a field. These results cannot establish whether either model can resolve conflicting values between branches. The check was added after inspecting the answers. It compares the archived AVX-512 and AVX2 records for both schedules and requires identical request traces across CPU paths.

## One question at a time

In the [first four-history experiment](prefix-blocks/interleaved/summary.md) and its [dense Qwen follow-up](prefix-blocks/interleaved/dense/summary.md), each model gave exactly the same responses with one and four prompt histories. We applied the same strict rule after inspecting the answers.

| Model | Eight questions above | Seven questions with an eviction |
| --- | ---: | ---: |
| Granite | 0/8 | 1/7 |
| Qwen3 0.6B | 2/8 | 2/7 |
| Qwen2.5 1.5B | 5/8 | 0/7 |
| Qwen3 4B | 8/8 | 7/7 |

Granite returned `Paris.` for Amina, adding punctuation. It used the right team in a sentence for Bruno and the right city in a truncated sentence for Jacob. It also made substantive errors, such as answering Bern for Ingrid. Qwen3 returned Vera's and Fatima's desk codes exactly but answered several other questions with unrelated desk codes. Both models struggled to extract the requested field from 72 entries.

The seven-question check uses a smaller directory for each of five branches. It asks only for cities. The [request order](prefix-blocks/interleaved/README.md#what-was-measured) tests returning to a cached document and revisiting one that has been removed. These data overlap the original directory. The two queues serve as checks on model behavior and cache consistency.

Qwen2.5 answered all seven city questions in full sentences, so none met the exact-field requirement. Five sentences contained the correct city. It gave Miami for Willem instead of Bern and Osaka for Ingrid instead of Dallas. Qwen3 4B returned the requested field alone on all 15 questions.

## Check every response

Run the following commands from the repository root with Python 3.11 or newer. No weights are needed.

~~~sh
python3 -BS results/desktop/batching/prefix-blocks/dense/window/collect.py
python3 -BS results/desktop/batching/prefix-blocks/interleaved/collect.py
python3 -BS results/desktop/batching/prefix-blocks/interleaved/dense/collect.py
python3 -BS results/desktop/batching/check_fields.py
~~~
