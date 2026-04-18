import argparse
import shutil
import subprocess
from pathlib import Path


def export(saved_model_dir: Path, out_dir: Path):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "tensorflowjs_converter",
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        "--signature_name=serving_default",
        "--saved_model_tags=serve",
        str(saved_model_dir),
        str(out_dir),
    ]
    subprocess.run(cmd, check=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--saved-model", required=True)
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "model"))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    saved_model_dir = Path(args.saved_model).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not saved_model_dir.exists():
        raise SystemExit(f"SavedModel tidak ditemukan: {saved_model_dir}")
    export(saved_model_dir, out_dir)
    print("Selesai:", str(out_dir))
