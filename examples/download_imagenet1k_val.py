import argparse
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen

WNID_RE = re.compile(r"^n\d{8}$")


def download_file(url: str, dst_path: Path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    req = urlopen(url)
    total = req.headers.get("Content-Length")
    total = int(total) if total is not None else None
    downloaded = 0
    chunk_size = 1024 * 1024
    with open(tmp_path, "wb") as f:
        while True:
            chunk = req.read(chunk_size)
            if not chunk: break
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                print(
                    f"\rDownloading... {downloaded * 100.0 / total:6.2f}% ({downloaded / 1e6:.1f}MB / {total / 1e6:.1f}MB)",
                    end="", flush=True)
            else:
                print(f"\rDownloading... {downloaded / 1e6:.1f}MB", end="", flush=True)
    print()
    tmp_path.replace(dst_path)


def extract_tar(archive_path: Path, extract_dir: Path):
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:*") as tf:
        tf.extractall(path=extract_dir)


def find_single_file(root: Path, pattern: str) -> Path:
    matches = list(root.rglob(pattern))
    if not matches: raise FileNotFoundError(f"Cannot find {pattern!r} under {root}")
    if len(matches) > 1: matches.sort(key=lambda p: (len(str(p)), str(p)))
    return matches[0]


def extract_wnids_from_meta(meta_path: Path):
    import numpy as np
    import scipy.io
    mat = scipy.io.loadmat(str(meta_path))
    synsets = mat["synsets"]

    def find_first_wnid(obj):
        if obj is None: return None
        if isinstance(obj, str): return obj if WNID_RE.match(obj) else None
        if isinstance(obj, (bytes, bytearray)):
            try:
                s = obj.decode("utf-8", errors="ignore")
            except:
                return None
            return s if WNID_RE.match(s) else None
        if isinstance(obj, (list, tuple, np.void)):
            for x in obj:
                v = find_first_wnid(x)
                if v: return v
            return None
        if isinstance(obj, np.ndarray):
            for x in obj.flat:
                v = find_first_wnid(x)
                if v: return v
            return None
        try:
            if hasattr(obj, "__dict__"):
                for v in obj.__dict__.values():
                    r = find_first_wnid(v)
                    if r: return r
        except:
            pass
        return None

    wnids = [find_first_wnid(syn) for syn in synsets.flat]
    wnids = [w for w in wnids if w is not None]
    uniq = list(dict.fromkeys(wnids))
    return uniq[:1000]


def prepare_imagenet1k_val_folder(out_root: Path, extracted_val_dir: Path, gt_txt: Path, meta_mat: Path,
                                  overwrite: bool):
    out_val_dir = out_root / "val"
    out_val_dir.mkdir(parents=True, exist_ok=True)
    wnids = extract_wnids_from_meta(meta_mat)

    with open(gt_txt, "r", encoding="utf-8") as f:
        gt_lines = [int(line.strip()) for line in f if line.strip()]

    missing = 0
    for idx, class_id in enumerate(gt_lines, start=1):
        wnid = wnids[class_id - 1]
        src_name = f"ILSVRC2012_val_{idx:08d}.JPEG"
        src_path = extracted_val_dir / src_name

        if not src_path.exists():
            missing += 1
            continue

        dst_dir = out_val_dir / wnid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / src_name

        if dst_path.exists():
            if overwrite:
                dst_path.unlink()
            else:
                continue
        shutil.move(str(src_path), str(dst_path))
        if idx % 5000 == 0: print(f"Prepared {idx}/{len(gt_lines)} images...")

    if missing: print(f"Warning: Missing {missing} images.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    work_dir = out_root / ".imagenet_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    val_tar = work_dir / "ILSVRC2012_img_val.tar"
    devkit_tar = work_dir / "ILSVRC2012_devkit_t12.tar.gz"

    val_extract_dir = work_dir / "ILSVRC2012_img_val"
    devkit_extract_dir = work_dir / "ILSVRC2012_devkit_t12"

    # 👇 关键修复：智能寻找散落的 50,000 张图片
    if (work_dir / "ILSVRC2012_val_00000001.JPEG").exists():
        print("Detected images scattered in work_dir. Using work_dir as source.")
        extracted_val_dir = work_dir
        val_extract_dir.mkdir(exist_ok=True)  # 建一个空文件夹防止触发重新解压
    else:
        extracted_val_dir = val_extract_dir
        if not val_extract_dir.exists():
            print("Extracting images into subfolder...")
            extract_tar(val_tar, val_extract_dir)

    if not devkit_extract_dir.exists(): extract_tar(devkit_tar, work_dir)

    gt_txt = find_single_file(devkit_extract_dir, "ILSVRC2012_validation_ground_truth.txt")
    meta_mat = find_single_file(devkit_extract_dir, "meta.mat")

    print("Preparing val folder structure...")
    prepare_imagenet1k_val_folder(out_root, extracted_val_dir, gt_txt, meta_mat, args.overwrite)
    print(f"Done. Prepared at: {out_root / 'val'}")


if __name__ == "__main__":
    if sys.stdout.encoding is None: sys.stdout.reconfigure(encoding="utf-8")
    main()
    # python ./examples/download_imagenet1k_val.py --out-root "C:\Users\随便\Desktop\ToMe-main\data" --overwrite