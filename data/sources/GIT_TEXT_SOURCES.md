# Git Text Sources

The corpus strategy is deliberately lightweight: reuse existing Git text files as-is. Do not require OCR, normalization, traditional/simplified conversion, chapter segmentation, deduplication, version-diff analysis, or per-document AI review before intake.

Keep only the source repository, source path, and observed source commit. Record a license only when the source repository actually declares one; otherwise write `not declared / verify before redistribution`. This index is a discovery aid, not a claim that every listed file is cleared for redistribution or already admitted as Gold.

## High-value source repositories

### 1. cinagroup/cinaclassics

- Repository: https://github.com/cinagroup/cinaclassics
- Observed branch: `master`
- Observed commit: `d4a8fcbdb6c9d563280a57917f1c871292c153a3`
- README describes 15,694 ancient Chinese works in UTF-8 Markdown and says its texts derive from the 殆知阁古代文献 dataset.
- Useful existing files:
  - `易藏/易经/周易.md`
  - `道藏/藏外/老子道德经（晋王弼）.md`
  - `道藏/藏外/老子道德经（河上公撰）.md`
  - `道藏/藏外/马王堆帛书之老子乙本.md`
- License: no repository-level license declaration was found in the inspected root/README; treat as source candidate and verify before redistribution.

### 2. alexamies/chinesenotes.com

- Repository: https://github.com/alexamies/chinesenotes.com
- Observed branch: `master`
- Observed commit: `a9e531d3097837ae784480a48a3b4cad42685b65`
- Useful existing text paths:
  - `corpus/daodejing/daodejing001.txt`
  - `corpus/yijing/yijing001.txt` through `corpus/yijing/yijing064.txt`
  - `data/corpus/daodejing.csv`
  - `data/corpus/yijing.csv`
  - `data/licenses.txt`
- The individual text files cite Wikisource as their source. The repository includes a license vocabulary (including Public domain), but a per-file license mapping should be consulted before redistribution.

### 3. wangxb96/Classical-Chinese-Text-Dataset

- Repository: https://github.com/wangxb96/Classical-Chinese-Text-Dataset
- Observed branch: `main`
- Observed commit: `1022b9d7dc7689d837684269a54b045f4c2f5119`
- Existing files: `data/yijing.json`, `data/yijing_V2.1.json`.
- README describes a dataset containing 《易经》 and 《道德经》 and states MIT licensing, but the inspected Git tree did not contain a LICENSE file and did not contain the advertised Dao De Jing data file. Keep as a lead, not a verified source package.

## Intake rule

Copy a useful text file directly into the corpus when needed, preserving its text and recording the exact source path/commit. Do not block intake on optional cleanup or AI review. Keep uncertain provenance/license status visible; do not label such material as fully cleared for redistribution or verified Gold. 《道德经》 is a required core text and must be included in the corpus acquisition.