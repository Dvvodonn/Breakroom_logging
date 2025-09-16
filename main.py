from pathlib import Path
import zipfile
import os
import csv
import math
import cv2
from ultralytics import YOLO
import subprocess
import re
import torch
import concurrent.futures
from threading import Lock


class main:
    def __init__(
            self,
            device: str = 'cuda:0',
            model: str = 'sort_line_3.pt',  # accepts a local path as well
            thr: float = 0.45,
            iou: float = 0.5,
            classes: str = 'person',
            use_all_gpus: bool = False
    ):
        """
        Args:
            device: Torch device for inference, e.g. 'cuda:0' or 'cpu'.
            model: Path or name of a YOLOv8 model file.
            thr: Confidence threshold for detections.
            classes: Class name to filter on (default 'person'). Use None to keep all classes.
            use_all_gpus: If True, use all available GPUs for processing.
        """
        self.device = device
        self.model_path = model
        self.thr = float(thr)
        self.iou = float(iou)
        self.classes = classes
        self.use_all_gpus = use_all_gpus
        self._model = None  # lazy-load
        self._models = {}  # for multi-GPU
        self._write_lock = Lock()  # for thread-safe CSV writing
        
        # Get available GPU devices
        if use_all_gpus and torch.cuda.is_available():
            self.gpu_devices = [f'cuda:{i}' for i in range(torch.cuda.device_count())]
            print(f"Using {len(self.gpu_devices)} GPUs: {self.gpu_devices}")
        else:
            self.gpu_devices = [device]

    # ---------------------------
    # internal helpers
    # ---------------------------
    def _load_model(self, device=None):
        if device is None:
            device = self.device
            
        if not self.use_all_gpus:
            if self._model is None:
                self._model = YOLO(self.model_path)
            return self._model
        else:
            # Load model for specific GPU
            if device not in self._models:
                self._models[device] = YOLO(self.model_path)
            return self._models[device]

    def _get_class_indices(self, model):
        """Return list of class indices to keep based on self.classes (by name)."""
        if self.classes in (None, '', 'all'):
            return None
        # map name -> id using model.names
        names = getattr(model, 'names', None)
        if isinstance(self.classes, (list, tuple)):
            wanted = set(str(x).strip().lower() for x in self.classes)
        else:
            wanted = {str(self.classes).strip().lower()}
        if isinstance(names, dict):
            indices = [i for i, n in names.items() if str(n).lower() in wanted]
            if indices:
                return indices

    def _process_frame_batch(self, frame_data_list, device):
        """Process a batch of frames on a specific GPU device."""
        model = self._load_model(device)
        classes_idx = self._get_class_indices(model)
        
        results = []
        for sec, frame in frame_data_list:
            if frame is None:
                results.append((sec, 0))
                continue
                
            _gen = model.predict(source=frame, conf=self.thr, iou=self.iou, 
                               device=device, classes=classes_idx, verbose=False, stream=True)
            res = next(_gen)
            boxes = getattr(res, 'boxes', None)
            n_people = 0
            if boxes is not None:
                xyxy = getattr(boxes, 'xyxy', None)
                if xyxy is not None:
                    if classes_idx is not None:
                        try:
                            n_people = int(xyxy.shape[0])
                        except Exception:
                            n_people = 0
                    else:
                        names = getattr(model, 'names', {})
                        cls_ids = getattr(boxes, 'cls', None)
                        if cls_ids is not None:
                            try:
                                n_people = sum(1 for c in cls_ids.tolist() 
                                             if str(names.get(int(c), '')).lower() == 'person')
                            except Exception:
                                n_people = 0
            
            results.append((sec, n_people))
        
        return results
        # If name mapping not available or no match, return None (no filtering)
        return None

    def _existing_video_output(self, out_dir: Path, src_path: Path):
        """Return an existing annotated video path if present, else None.
        Looks under out_dir/<src_stem>/ for a file with the same stem as source and a video extension.
        """
        run_dir = out_dir / src_path.stem
        if not run_dir.exists():
            return None
        exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        candidates = []
        for p in run_dir.iterdir():
            try:
                if p.is_file() and p.suffix.lower() in exts and p.stem == src_path.stem:
                    candidates.append(p)
            except Exception:
                pass
        if candidates:
            # pick the newest
            return str(max(candidates, key=lambda x: x.stat().st_mtime).resolve())
        # fallback: accept any video in the run_dir if stems don't match (some writers change names)
        for p in run_dir.glob('*'):
            if p.is_file() and p.suffix.lower() in exts:
                return str(p.resolve())
        return None

    # ---------------------------
    # public API (archive handling)
    # ---------------------------
    def unzip(self, zip_file,tab):
        """Unzips folder, goes inside folder and returns the first .mp4 file path.

        Always extracts the archive contents into a folder with the same name as the .zip (suffix removed),
        then searches recursively for the first .mp4 and returns its absolute path.
        """
        zip_path = Path(zip_file).expanduser().resolve()
        if not zip_path.exists():
            raise FileNotFoundError(f"Zip not found: {zip_path}")

        extract_dir = zip_path.with_suffix("")  # same name, no .zip
        if not extract_dir.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(extract_dir)
        # else: reuse existing extract_dir and its contents

        # Find the first mp4 matching the required pattern within the extracted content
        
        all_mp4s = sorted(extract_dir.rglob("*.mp4"))
        mp4s = [p for p in all_mp4s if p.name.endswith(f"Sort_Line_-_0{tab.split('_')[-1]}.mp4")]
        if not mp4s:
            raise FileNotFoundError(f"No .mp4 ending with 'Sort_Line_-_0{tab.split('_')[-1]}.mp4' found inside {extract_dir}")
        #pattern = re.compile(r"Break-Training_Room\.mp4$")
        
        #all_mp4s = sorted(extract_dir.rglob('*.mp4'))
        #print(f"[unzip] All .mp4 files found in {extract_dir}:")
        #for f in all_mp4s:
        #    print(f"  - {repr(f.name)}")
        #mp4s = [f for f in all_mp4s if pattern.match(f.name)]
        #if not mp4s:
        #    raise FileNotFoundError(f"No .mp4 matching pattern found inside {extract_dir}")
        return str(mp4s[0].resolve())

    def reencode_yuv420(self, video_file, out_dir=None):
        src_path = Path(video_file).expanduser().resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Video not found: {src_path}")

        if out_dir is None:
            out_dir = src_path.parent
        else:
            out_dir = Path(out_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)

        target = out_dir / f"{src_path.stem}_yuv420.mp4"

        # Build ffmpeg command: force even dimensions and yuv420p, copy/encode audio to AAC
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src_path),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(target)
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg and try again.")

        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}). stderr:\n{proc.stderr}")

        return str(target.resolve())

    def copy_video_to_outdir(self, video_file, out_dir):
        """Copy the given MP4 video into the specified out_dir.

        Args:
            video_file (str): Path to the source .mp4 video file.
            out_dir (str|Path): Directory where the copy should be placed.
        Returns:
            str: Path to the copied video file.
        """
        src_path = Path(video_file).expanduser().resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Video not found: {src_path}")
        if src_path.suffix.lower() != ".mp4":
            raise ValueError(f"Only .mp4 files are supported, got {src_path.suffix}")

        out_dir = Path(out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / src_path.name

        # If file already exists, reuse it
        if target.exists() and target.stat().st_size > 0:
            return str(target.resolve())

        import shutil
        shutil.copy2(src_path, target)
        return str(target.resolve())

    def video(self, video_file, out_dir):
        """Runs inference on a video and writes a video with drawn boxes.

        If an annotated video already exists in out_dir for this source, reuse it.
        Returns the path to the existing or newly written file.
        """
        model = self._load_model()
        classes_idx = self._get_class_indices(model)

        out_dir = Path(out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        src_path = Path(video_file).expanduser().resolve()

        # Warn if odd dimensions (yuv420 encoders require even dims)
        cap_chk = cv2.VideoCapture(str(src_path))
        if cap_chk.isOpened():
            w_chk = int(cap_chk.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h_chk = int(cap_chk.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if w_chk % 2 or h_chk % 2:
                print(f"[video] Warning: source has odd size {w_chk}x{h_chk}; some writers may fail for yuv420.")
        cap_chk.release()

        run_name = src_path.stem

        # Pick up where we left off
        existing = self._existing_video_output(out_dir, src_path)
        if existing:
            return existing

        # Run prediction with Ultralytics saving automatically
        _ = model.predict(
            source=str(src_path),
            conf=self.thr,
            iou=self.iou,
            device=self.device,
            save=True,
            project=str(out_dir),
            name=run_name,
            classes=classes_idx,
            verbose=False,
            stream=True
        )

        # Detect actual saved file
        produced = self._existing_video_output(out_dir, src_path)
        if produced:
            return produced

        # Fallback
        return str((out_dir / run_name / src_path.name).resolve())

    def metadata(self, video_file, out_dir):
        """Writes per-second counts to CSV as <timestamp>,<#people>.

        If the CSV already exists and is non-empty, it is reused.
        The file name is <video_file>.csv and is created under out_dir.
        Returns the CSV path.
        """
        out_dir = Path(out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        src_path = Path(video_file).expanduser().resolve()
        csv_path = out_dir / f"{src_path.stem}.csv"

        # Pick up where we left off: if CSV exists and has content, reuse it
        if csv_path.exists():
            try:
                if csv_path.stat().st_size > 0:
                    print(f"[metadata] Reusing existing CSV at {csv_path}")
                    return str(csv_path.resolve())
            except Exception:
                pass

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {src_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_secs = int(math.floor(total_frames / fps)) if total_frames > 0 else 0

        if not self.use_all_gpus or len(self.gpu_devices) == 1:
            # Single GPU processing (original method)
            return self._metadata_single_gpu(cap, csv_path, fps, duration_secs)
        else:
            # Multi-GPU processing
            return self._metadata_multi_gpu(cap, csv_path, fps, duration_secs)

    def _metadata_single_gpu(self, cap, csv_path, fps, duration_secs):
        """Original single GPU metadata processing."""
        model = self._load_model()
        classes_idx = self._get_class_indices(model)
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            for sec in range(max(1, duration_secs + 1)):
                frame_idx = int(sec * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                _gen = model.predict(source=frame, conf=self.thr, iou=self.iou, 
                                   device=self.device, classes=classes_idx, verbose=False, stream=True)
                res = next(_gen)
                boxes = getattr(res, 'boxes', None)
                n_people = 0
                if boxes is not None:
                    xyxy = getattr(boxes, 'xyxy', None)
                    if xyxy is not None:
                        if classes_idx is not None:
                            try:
                                n_people = int(xyxy.shape[0])
                            except Exception:
                                n_people = 0
                        else:
                            names = getattr(model, 'names', {})
                            cls_ids = getattr(boxes, 'cls', None)
                            if cls_ids is not None:
                                try:
                                    n_people = sum(1 for c in cls_ids.tolist() 
                                                 if str(names.get(int(c), '')).lower() == 'person')
                                except Exception:
                                    n_people = 0

                h = sec // 3600
                m = (sec % 3600) // 60
                s = sec % 60
                ts = f"{h:02d}:{m:02d}:{s:02d}"
                writer.writerow([ts, n_people])

        cap.release()
        return str(csv_path.resolve())

    def _metadata_multi_gpu(self, cap, csv_path, fps, duration_secs):
        """Multi-GPU metadata processing."""
        # Read all frames first
        print(f"[metadata] Reading frames for multi-GPU processing...")
        frames_data = []
        
        for sec in range(max(1, duration_secs + 1)):
            frame_idx = int(sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            frames_data.append((sec, frame if ok else None))
        
        cap.release()
        
        # Split frames across GPUs
        num_gpus = len(self.gpu_devices)
        batch_size = max(1, len(frames_data) // num_gpus)
        frame_batches = []
        
        for i in range(num_gpus):
            start_idx = i * batch_size
            if i == num_gpus - 1:  # Last GPU gets remaining frames
                end_idx = len(frames_data)
            else:
                end_idx = (i + 1) * batch_size
            frame_batches.append(frames_data[start_idx:end_idx])
        
        print(f"[metadata] Processing {len(frames_data)} frames across {num_gpus} GPUs...")
        
        # Process batches in parallel
        all_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_gpus) as executor:
            futures = []
            for i, batch in enumerate(frame_batches):
                if batch:  # Only submit non-empty batches
                    device = self.gpu_devices[i]
                    future = executor.submit(self._process_frame_batch, batch, device)
                    futures.append(future)
            
            # Collect results
            for future in concurrent.futures.as_completed(futures):
                batch_results = future.result()
                all_results.extend(batch_results)
        
        # Sort results by timestamp and write to CSV
        all_results.sort(key=lambda x: x[0])
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            for sec, n_people in all_results:
                h = sec // 3600
                m = (sec % 3600) // 60
                s = sec % 60
                ts = f"{h:02d}:{m:02d}:{s:02d}"
                writer.writerow([ts, n_people])
        
        return str(csv_path.resolve())