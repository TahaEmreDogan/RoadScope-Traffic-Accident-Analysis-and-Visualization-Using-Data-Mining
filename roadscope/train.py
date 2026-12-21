import argparse
import hashlib
import json
from pathlib import Path
from src.preprocessing.data import DEFAULT_CSV, ROOT, export_frame, prepare, read_csv
from src.classification.training import REPORT_DIR, train_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--train-limit", type=int, default=12000, help="0 tüm eğitim verisi")
    parser.add_argument("--test-limit", type=int, default=4000, help="0 tüm test verisi")
    parser.add_argument("--export-processed", action="store_true", help="Temizlenmiş CSV dosyasını yaz")
    args = parser.parse_args()
    data, stats = prepare(read_csv(args.csv))
    print(stats, flush=True)
    if args.export_processed:
        path = ROOT / "data/processed/collisions_clean.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        export_frame(data).to_csv(path, index=False, encoding="utf-8-sig")
        print(f"CSV: {path}", flush=True)
    result = train_models(data, train_limit=args.train_limit, test_limit=args.test_limit,
                          progress=lambda i, n, name: print(f"{i}/{n} {name}", flush=True))
    result["source_sha256"] = hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
    (REPORT_DIR / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["split"])
