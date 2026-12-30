"""Read six public bundles in chronological order. No GPU or qualification verdict."""
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import public_bench


def analyze(root):
    data = {}
    base = None
    seen = set()
    for name in ("1a", "1b", "2b", "2a", "3a", "3b"):
        folder = root / name
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (manifest["synthetic"] or manifest.get("failed_checks")
                or manifest["repeats"] != 1 or (base and manifest != base)):
            raise ValueError("incompatible manifests")
        base = manifest
        complete = public_bench.report(folder)
        rows = [json.loads(line) for line in (folder / "attempts.jsonl").read_bytes().splitlines()]
        with (folder / "attempts.csv").open(encoding="utf8", newline="") as f:
            validated = list(csv.DictReader(f))
        if len(rows) != len(validated) or len(rows) != 15:
            raise ValueError("incomplete series")
        identity = public_bench.digest(validated)
        if identity in seen:
            raise ValueError("duplicate half")
        seen.add(identity)
        if complete != all(r["status"] == "pass" for r in rows):
            raise ValueError("unexpected report result")
        for row, report in zip(rows, validated, strict=True):
            if any(str(row[k]) != report[k] for k in ("capacity","repeat","case","status")):
                raise ValueError("regenerate all six reports first")
            for key in public_bench.PEAKS:
                if not report[key]:
                    row.pop(key, None)
            data[name,row["capacity"],row["case"],row["repeat"]] = row
    fields = ("prompt","cached","output","steps","cache_source","placement","cache_ram_active","cache_ram_bytes","output_sha256")
    metrics = ("prefill_tps","decode_tps","first_token_s","visible_s","s_per_token","wall_s","ram_mib","vram_mib")
    with (root/"noise.csv").open("w", newline="",encoding="utf8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["capacity","case","metric","n","median","min","max","B/A_1","B/A_2","B/A_3","noise_fraction"])
        for cap in base["capacities"]:
            for case in ("cold","warm"):
                pairs = []
                for number in "123":
                    names = [number + side for side in "ab"]
                    checks = [data[n,cap,k,r] for n in names for k in ("cold","warm") for r in (0,1)]
                    if any(r["status"] != "pass" for r in checks):
                        pairs.append(None)
                        continue
                    pairs.append([data[n,cap,case,1] for n in names])
                series = [row for pair in pairs if pair for row in pair]
                if len({tuple(r[k] for k in fields) for r in series}) > 1:
                    raise ValueError(f"unmatched {cap} {case}")
                for metric in metrics:
                    values = [r.get(metric) for r in series]
                    if metric in public_bench.PEAKS:
                        values = [v if type(v) in (int, float) and 0 < v < float("inf") else None
                                  for v in values]
                    if not values or None in values:
                        writer.writerow([cap,case,metric,len(values)-values.count(None)]+["n/a"]*7)
                        continue
                    ratios = [pair[1][metric]/pair[0][metric] if pair else "n/a" for pair in pairs]
                    noise = max(max(r,1/r)-1 for r in ratios) if all(pairs) else "n/a"
                    writer.writerow([cap,case,metric,len(values),statistics.median(values),min(values),max(values),
                                     *ratios,noise])

if __name__ == "__main__":
    import shutil
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--current", action="store_true", help="use the complete retry-aware calibration")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    if args.current:
        source /= "current"
    root = args.root
    root.mkdir()
    for name in ("1a", "1b", "2b", "2a", "3a", "3b"):
        shutil.copytree(source / name, root / name)
    analyze(root)
