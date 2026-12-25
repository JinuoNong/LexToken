"""Check LexToken result files without re-running the timing experiments."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(condition, field):
    if not condition:
        raise ValueError(field)


def load(folder, experiment):
    def reject(text):
        raise ValueError(text)
    return json.loads((folder / f"{experiment}.json").read_text(encoding="utf-8-sig"),
                      parse_constant=reject)


def check_sort(obj, groups, arms):
    n = obj["n"]
    require(n == 5_000_000 and obj["reps"] == 4 and obj["threads"] == 16, "full sort")
    require([c["G"] for c in obj["configs"]] == groups, "group counts")
    rows = [r for r in obj["trial_records"] if "arm" in r]
    require(len(rows) == 4 * len(arms) * len(groups), "sort trials")
    require(all(r["verified_rows"] == n for r in rows), "permutation check")
    for c in obj["configs"]:
        require(c.get("union_maps_equal", True), "rank maps")
        for arm in arms:
            obs = [r for r in rows if r["G"] == c["G"] and r["arm"] == arm]
            require(sorted(r["pos"] for r in obs) == list(range(4)), "rotation")
            require(sorted(r["trial"] for r in obs) == list(range(4)), "trial ids")
            require(all(math.isclose(r["cold_ms"], r["prep_ms"] + r["sort_ms"],
                                     abs_tol=1e-4) for r in obs), "trial accounting")
            require(median(r["cold_ms"] for r in obs) == c[arm]["cold_ms"], "cold median")
        print(c["G"], *(round(c[arm]["cold_ms"], 2) for arm in arms),
              "best:", min(arms, key=lambda arm: c[arm]["cold_ms"]))


def check_history(h, plans, threads=16):
    require(h["n"] == 5_000_000 and not h["errors"] and h["trials"] == 9
            and h["threads"] == threads, "history scope")
    require(h["users"] + h["counts"][0][0] == h["n"], "first lag")
    require(len(h["counts"]) == 16, "history shape")
    prev, limit = 0, h["n"]
    for pairs, matches in h["counts"]:
        require(0 <= matches <= pairs and 0 <= pairs-prev <= limit, "lag counts")
        limit, prev = pairs-prev, pairs
    require(h["two"]["bytes"] == 2 * sum(h["vocab"]), "endpoint bytes")
    for name in plans:
        trials = h[name]["cumulative_ms"]
        require(len(trials) == 9 and all(len(t) == 16 for t in trials), "lag trials")
        require(all(all(math.isfinite(t) and t > s for s, t in zip([0] + row, row))
                    for row in trials), "elapsed time")
        require(list(map(median, zip(*trials))) == h[name]["median_ms"], "lag median")
    print("lag pairs matches", *plans, "wins(two vs direct)")
    for i, (pairs, matches) in enumerate(h["counts"]):
        wins = sum(x[i] < y[i] for x, y in zip(h["two"]["cumulative_ms"],
                                               h["direct"]["cumulative_ms"]))
        print(i+1, pairs, matches, *(round(h[n]["median_ms"][i], 3) for n in plans), wins)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, help="Check all files listed in a ZIP manifest")
    args = parser.parse_args()
    if args.manifest:
        for line in args.manifest.read_text(encoding="utf-8").splitlines():
            digest, path = line.split("  ", 1)
            require(hashlib.sha256((args.manifest.parent / path).read_bytes()).hexdigest()
                    == digest, path)
    s, c, r, h, b = (load(args.folder, f"e{i:03d}") for i in range(19, 24))
    require(s["column_sha256"] == r["column_sha256"], "URL inputs")
    print("e019 G direct decode tree early")
    check_sort(s, [20, 50, 100, 200, 500, 1000], ["direct", "decode", "tree", "early"])
    print("e021 G resume32 restart32 decode32 decode12")
    check_sort(r, [20, 50, 200, 1000], ["resume32", "restart32", "decode32", "decode12"])
    require(c["trials"] == 9 and c["threads"] == 16, "e020 trials")
    for scope in ["native", "resegmented"]:
        a = c[scope]
        require(a["n"] == 5_000_000 and not a["errors"], scope)
        require(scope == "native" or a["equal"] == a["n"], "resegmentation")
        require(a["two"]["bytes"] == 2 * sum(a["vocab"]), "two arrays")
        for name in ["direct", "five", "two", "residual"]:
            arm = a[name]
            for key in ["build", "scan", "total"]:
                t = arm[key + "_trials"]
                require(len(t) == 9 and all(math.isfinite(x) and x >= 0 for x in t)
                        and median(t) == arm[key + "_ms"], key)
            print("e020", scope, name, arm["bytes"], arm["scan_ms"], arm["total_ms"])
    require(all(h[k] == b[k] for k in ["vocab", "counts", "users"]), "history inputs")
    require(b["head2"]["bytes"] == b["two"]["bytes"] == b["head8"]["bytes"] // 4,
            "prefix cache budget")
    check_history(h, ["direct", "five", "two", "residual"])
    check_history(b, ["direct", "head2", "two", "head8"])
    for name, threads in [("e023_repeat", 16), ("e023_serial", 1)]:
        other = args.folder / (name + ".json")
        if not other.exists():
            print("not present:", name)
            continue
        print(name)
        run = load(args.folder, name)
        require(all(run[k] == b[k] for k in ["vocab", "counts", "users"]), name)
        require(run["head2"]["bytes"] == run["two"]["bytes"] == run["head8"]["bytes"] // 4,
                name + " budget")
        check_history(run, ["direct", "head2", "two", "head8"], threads)
    print("PASS e019-e023")


if __name__ == "__main__":
    main()
