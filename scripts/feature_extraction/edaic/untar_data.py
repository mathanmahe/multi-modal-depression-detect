import os
import argparse
from tqdm import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root-dir", type=str, default="./data/E-DAIC/backup/")
    parser.add_argument("--dest-dir", type=str, default="./data/E-DAIC/data/")
    args = parser.parse_args()

    tar_files = sorted( os.listdir(args.root_dir) )

    for tar_file in tqdm(tar_files):
        tar_path = os.path.join(args.root_dir, tar_file)
        os.system(f"tar -xf {tar_path} -C {args.dest_dir}")

    # Rename directories to remove "_P" from their names
    for dir_name in os.listdir(args.dest_dir):
        if dir_name.endswith("_P"):
            old_dir_path = os.path.join(args.dest_dir, dir_name)
            new_dir_name = dir_name.replace("_P", "")
            new_dir_path = os.path.join(args.dest_dir, new_dir_name)
            os.rename(old_dir_path, new_dir_path)
