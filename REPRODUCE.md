# Reproducibility Guide (LexToken)

All C++17 benchmark kernels and standalone Python runners live in `src/` (with earlier prototypes in `src/archive/`). Recorded experiment outputs live in `observed/`, and the offline verifier lives in `scripts/verify_results.py`.

## 1. Offline Verification (No External Datasets Required)

Requires only Python 3.9+ standard library. Verifies file checksums in `SHA256SUMS` and recomputes all trial medians, rotation orders, space budgets, and parity counts for `e019`–`e023`:

```bash
python3 scripts/verify_results.py observed --manifest SHA256SUMS
```

## 2. Environment & Datasets

- **Hardware / OS used in paper:** Intel Xeon Gold 6326 (16 physical cores pinned via `taskset -c 0-15`; single-core runs pinned to core `0`), little-endian Linux x86-64, GCC 9.4.0 (`-O3 -std=c++17 -fopenmp -pthread`), Python 3.10.20, NumPy 1.26.4, PyArrow 25.0.1, DuckDB 1.5.6.
- **ClickBench:** Download the first five 1M-row shards (`hits_0.parquet` through `hits_4.parquet`) into `./clickbench` (or pass `--data /path/to/clickbench` / set `CLICKBENCH_GLOB`). Required columns: `URL`, `Referer`, `UserID`, `EventTime`, `WatchID`.
- **TPC-H:** Generated via DuckDB `CALL dbgen(sf=1)` / `sf=2` inside the corresponding runners (`runner_e010.py`–`runner_e016.py`).
- **Llama-3.1 Tokenizer (optional, for `runner_e011.py` LLM vocabulary test):** Set `LLAMA_TOK_JSON=/path/to/tokenizer.json`.

If your CPU does not support Ice Lake instructions, replace `-march=icelake-server` with `-march=native`.

## 3. Replaying Cross-Dictionary Experiments (`e019`–`e023`)

Run from `src/` with `DATA` set to the absolute path of the ClickBench Parquet directory (`hits_0.parquet`..`hits_4.parquet`):

```bash
cd src
set -euo pipefail
ulimit -c 0
export CUDA_VISIBLE_DEVICES="" OMP_DYNAMIC=false OPENBLAS_NUM_THREADS=1
: "${DATA:?Set DATA to the directory containing hits_0.parquet..hits_4.parquet}"
mkdir -p ../smoke ../replay

for e in e019 e020 e021 e022 e023; do
  g++ -O3 -std=c++17 -march=icelake-server -fopenmp -pthread -Wall -Wextra -Werror     "lex_token_${e}.cpp" -o "lex_token_${e}"
  "./lex_token_${e}" --self-test
  taskset -c 0-15 python3 "runner_${e}.py" --data "$DATA" --smoke-only --out "../smoke/${e}.json"
  taskset -c 0-15 python3 "runner_${e}.py" --data "$DATA" --out "../replay/${e}.json"
done

taskset -c 0-15 python3 runner_e023.py --data "$DATA" --out ../replay/e023_repeat.json
taskset -c 0 python3 runner_e023.py --data "$DATA" --serial --smoke-only --out ../smoke/e023_serial.json
taskset -c 0 python3 runner_e023.py --data "$DATA" --serial --out ../replay/e023_serial.json

cd ..
python3 scripts/verify_results.py replay
```

### Mapping of `e019`–`e023` to Paper Sections

| Experiment | Scope & Timing | Paper Location |
|---|---|---|
| `e019` | First full sort across 20 to 1,000 independent 16K row-group dictionaries (4 rotated trials, full permutation check) | Table 6, Table A3 |
| `e020` | 5M cross-dictionary row comparisons (two endpoints vs. five lookup arrays, byte-free suffix cuts) | Theorem 4.2, Corollary 4.3, Table 5 |
| `e021` | 32-byte prefix cursor vs. re-read vs. decoded sort keys (4 rotated trials, 16 threads) | Table A11 |
| `e022` | Same-user historical URL–Referer comparisons (1 build + 16 lag scans, 35.52M valid pairs) | Section 6.4, Supplement E |
| `e023` | Equal-space byte-prefix cache controls (2B / 8B per token; 16-thread + repeat + 1-thread serial) | Section 6.4, Supplement E |

## 4. Replaying Single-Dictionary, Codec, & Engine Suites (`e010`–`e018`)

Each `lex_token_e0NN.cpp` (`e010`–`e018`) builds as both a standalone `--self-test` binary and a zero-copy `ctypes` shared library (`liblextoken_e0NN.so`) invoked by `runner_e0NN.py`:

```bash
cd src
export CLICKBENCH_GLOB="$DATA/hits_*.parquet"

# Example: e016 unified evaluation suite
g++ -O3 -std=c++17 -march=icelake-server -fopenmp -pthread -shared -fPIC   lex_token_e016.cpp -o liblextoken_e016.so
taskset -c 0-15 python3 runner_e016.py --out ../replay/e016.json

# Example: e018 D/N crossover sweep
g++ -O3 -std=c++17 -march=icelake-server -fopenmp -pthread -shared -fPIC   lex_token_e018.cpp -o liblextoken_e018.so
taskset -c 0-15 python3 runner_e018.py --out ../replay/e018.json
```
