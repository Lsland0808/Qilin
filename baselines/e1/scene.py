import os

REC = os.environ.get("QILIN_E1_SCENE") == "recommendation"
SCENE = "recommendation" if REC else "search"
RESULTS = "rec_results" if REC else "search_results"
REQUEST = "request_idx" if REC else "search_idx"
