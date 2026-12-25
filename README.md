# LexToken: Prefix-Interval Order and Cross-Dictionary Algebra on Compressed Strings

Official code, technical supplement, and reproducibility artifact for:

> **LexToken: Prefix-Interval Order and Cross-Dictionary Algebra on Compressed Strings**
> Wenjuan Wang\*, Jinuo Nong\*, Rui Xie\*, Jiawei Cheng\*, and Yibo Shang\*
> *Proceedings of the VLDB Endowment (PVLDB), Volume 20 (VLDB 2027)*
> (\*Equal contribution)

## Overview

Sorting a substring dictionary (FSST, OnPair, Tok65K, BPE) does not sort strings encoded with it: e.g., `ab` precedes `aba` in the dictionary, yet `abz` follows `abac`. **LexToken** places order information in the comparator rather than forcing prefix-free codebooks:

- **Intra-Dictionary Prefix Intervals:** Each token in a sorted dictionary carries one right endpoint (`SubEnd`) representing its interval of valid continuations. Disjoint intervals decide order immediately; containment certifies a common prefix that the comparator consumes directly.
- **Cross-Dictionary Algebra (Theorem 4.2 & Corollary 4.3):** Comparing strings encoded under two independent dictionaries requires only one endpoint per token per dictionary (replacing five lookup arrays and cutting metadata size by 60%). When token boundaries disagree, exit order and two cuts compile all remaining comparisons into integer tests using 4 bytes of metadata per dictionary byte.
- **Relational Operators & Honest Boundaries:** Supports first-token three-way filtering (`LUT_0`), prefix-aware sorting, cross-dictionary rule-interval joins (`RuleDir`), homomorphic rolling hashes for non-canonical deduplication/grouping, ASCII case-folding quotients, and isolated evaluation of multi-row-group full sorting (where decoding wins for a first full sort across 20–1,000 row groups).

## Repository Structure

```text
LexToken/
├── README.md
├── REPRODUCE.md                      # Step-by-step build, data prep, and replay instructions
├── LICENSE                           # MIT License
├── SHA256SUMS                        # SHA-256 manifest for e019-e023 code and observed outputs
├── docs/
│   └── supplementary.pdf             # Technical Supplement (complete proofs & extended tables)
├── src/                              # C++17 engines & standalone Python runners
│   ├── lex_token_e019.cpp ... e023.cpp  # Cross-dictionary & multi-RG sort/history benchmarks
│   ├── runner_e019.py ... e023.py       # Portable runners for e019-e023
│   ├── lex_token_e010.cpp ... e018.cpp  # Single-dict, codec controls, DuckDB/HOPE/D/N suites
│   ├── runner_e010.py ... e018.py       # Portable standalone runners for e010-e018
│   └── archive/                         # Earlier prototypes & ablation engines (e001-e009)
├── scripts/
│   └── verify_results.py             # Standard-library offline verifier for observed outputs
└── observed/                         # Clean recorded JSON & log outputs
    ├── e019.json ... e023_serial.json   # Recorded cross-dictionary trials (+ smoke/)
    └── prior_runs/                      # Recorded e001-e018 JSON outputs
```

## Quick Start: Offline Verification

No external datasets or compiler are needed to verify the manifest checksums and recompute all trial summaries for `e019`–`e023` (Python 3.9+ standard library only):

```bash
python3 scripts/verify_results.py observed --manifest SHA256SUMS
```

For full compilation and replay instructions on ClickBench and TPC-H, see [REPRODUCE.md](REPRODUCE.md). Complete proofs and supplementary experimental tables are provided in [docs/supplementary.pdf](docs/supplementary.pdf).

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
