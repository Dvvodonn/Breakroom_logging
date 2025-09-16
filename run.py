from main import main
m = main(device='cuda:0', model='yolov8n.pt', thr=0.45, classes='person')

import os
import time
import pandas as pd

processing_log = pd.read_csv('processing_log.csv', index_col=0) 


# Loop over ZIP files in a given directory
base_dir = "/home/daveed/yolo"  # change this to your directory
for entry in processing_log['zip_file_name'].tolist(): #os.listdir(base_dir):
    print(f"Processing {entry}...")
    path = os.path.join(base_dir, entry)
    # Only handle regular files that end with .zip
    if not (os.path.isfile(path) and entry.lower().endswith('.zip')):
        continue
    try:
        t0 = time.time()
        video_file = m.unzip(path)  # returns first .mp4 found after extraction
        if any([x.startswith(video_file.split('/')[-1].split(".")[0]) for x in os.listdir('meta')]):
            print(f"[SKIP] CSV already exists for {entry}: meta/{video_file.split('.')[0]}.csv")
            continue
        t_unzip = time.time()
        video_file = m.reencode_yuv420(video_file)
        t_reenc = time.time()
        m.copy_video_to_outdir(video_file, out_dir='videos')
        t_copy = time.time()
        csv_path = m.metadata(video_file=video_file, out_dir='meta')
        t_meta = time.time()
        total = t_meta - t0
        print(f"OK: {entry} -> {csv_path}")
        print(
            "TIMINGS [" + entry + "]: "
            f"unzip={t_unzip - t0:.2f}s, "
            f"reencode={t_reenc - t_unzip:.2f}s, "
            f"copy={t_copy - t_reenc:.2f}s, "
            f"metadata={t_meta - t_copy:.2f}s, "
            f"total={total:.2f}s"
        )
    except Exception as e:
        elapsed = time.time() - t0 if 't0' in locals() else 0.0
        print(f"ERROR processing {entry} after {elapsed:.2f}s: {e}")
