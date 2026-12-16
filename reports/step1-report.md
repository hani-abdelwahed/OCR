# OCR engine comparison

CER/WER are means over files (lower is better). *_rag ignores diacritics, tatweel and alef/ya/ta-marbuta variants, which is what matters for RAG search.

| Engine | Files | CER | CER (RAG) | WER (RAG) | Sec/page |
|---|---|---|---|---|---|
| gemini-3.8-flash | 19 | 0.059 | 0.016 | 0.021 | 77.6 |
| nuqta-small | 30 | 0.038 | 0.026 | 0.042 | 35.7 |
| paddle-ar | 30 | 0.259 | 0.261 | 0.436 | 23.0 |

## Only the 19 files every engine has done (fair comparison)

| Engine | Files | CER | CER (RAG) | WER (RAG) | Sec/page |
|---|---|---|---|---|---|
| gemini-3.8-flash | 19 | 0.059 | 0.016 | 0.021 | 77.6 |
| nuqta-small | 19 | 0.040 | 0.025 | 0.030 | 17.1 |
| paddle-ar | 19 | 0.196 | 0.198 | 0.355 | 24.6 |

## CER (RAG) by language and document type

| Engine | ar/book | ar/form | ar/other | mixed/other |
|---|---|---|---|---|
| gemini-3.8-flash | 0.015 | 0.021 | nan | nan |
| nuqta-small | 0.000 | 0.177 | 0.012 | 0.022 |
| paddle-ar | 0.163 | 0.472 | 0.529 | 0.470 |

## CER (RAG) by how the ground truth was made

| Engine | text_layer+visual | visual |
|---|---|---|
| gemini-3.8-flash | 0.015 | 0.021 |
| nuqta-small | 0.000 | 0.088 |
| paddle-ar | 0.163 | 0.490 |

## Fallback simulation (local engine, then gemini-3.8-flash below the threshold)

**nuqta-small**

| Threshold | Sent to LLM | CER (RAG) |
|---|---|---|
| 0.00 | 0/19 | 0.025 |
| 0.80 | 0/19 | 0.025 |
| 0.85 | 0/19 | 0.025 |
| 0.90 | 0/19 | 0.025 |
| 0.93 | 1/19 | 0.011 |
| 0.95 | 1/19 | 0.011 |
| 0.97 | 1/19 | 0.011 |
| 0.99 | 16/19 | 0.014 |
| 1.01 | 19/19 | 0.016 |

**paddle-ar**

| Threshold | Sent to LLM | CER (RAG) |
|---|---|---|
| 0.00 | 0/19 | 0.198 |
| 0.80 | 5/19 | 0.121 |
| 0.85 | 8/19 | 0.074 |
| 0.90 | 12/19 | 0.043 |
| 0.93 | 17/19 | 0.021 |
| 0.95 | 19/19 | 0.016 |
| 0.97 | 19/19 | 0.016 |
| 0.99 | 19/19 | 0.016 |
| 1.01 | 19/19 | 0.016 |


## Worst files

| Engine | File | CER (RAG) | Confidence |
|---|---|---|---|
| paddle-ar | mof.decision.no_.420.of_.2025_p2.png | 0.764 | 0.4675309242386567 |
| paddle-ar | mof.qarar_.no_.450.of_.2026_p2.png | 0.616 | 0.5604188165024799 |
| paddle-ar | mof.qarar_.no_.450.of_.2026_p3.png | 0.603 | 0.6216775201149841 |
| paddle-ar | mof.qarar_.no_.450.of_.2026_p1.png | 0.533 | 0.6062427626858498 |
| paddle-ar | mof.qarar_.no_.450.of_.2026_p4.png | 0.487 | 0.7229709820736439 |
| paddle-ar | law.no_.149.150.151.of_.2026.retractation_p2.png | 0.464 | 0.8238773804444534 |
| paddle-ar | law_no._160_for_2024_p1.png | 0.437 | 0.5561319075524807 |
| paddle-ar | law.no_.153.of_.2026_p2.png | 0.404 | 0.7177132229010265 |
| paddle-ar | law.no_.150.of_.2026_p2.png | 0.354 | 0.6735377937555314 |
| paddle-ar | law.no_.152.of_.2026_p1.png | 0.344 | 0.7243106313820543 |
