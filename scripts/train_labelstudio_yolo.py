#!/usr/bin/env python3
"""Export local Label Studio rectangles, train YOLO, validate and predict."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sqlite3
import tempfile
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def prepare(args):
    db = args.ls_dir / 'label_studio.sqlite3'
    if not db.is_file():
        raise ValueError(f'Label Studio database not found: {db}')
    # Read transaction gives a consistent snapshot without modifying Label Studio.
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as con:
        con.row_factory = sqlite3.Row
        con.execute('BEGIN')
        projects = con.execute('SELECT id, label_config FROM project WHERE title=?',
                               (args.project,)).fetchall()
        if len(projects) != 1:
            raise ValueError(f'Expected exactly one project named {args.project!r}, found {len(projects)}')
        project = projects[0]
        config = ET.fromstring(project['label_config'])
        controls = config.findall('.//RectangleLabels')
        if len(controls) != 1:
            raise ValueError('Expected one RectangleLabels control')
        control = controls[0]
        image = next(e for e in config.iter('Image') if e.get('name') == control.get('toName'))
        field = image.attrib['value'].removeprefix('$')
        names = [e.attrib['value'] for e in control.findall('Label')]
        if not names or len(set(names)) != len(names):
            raise ValueError('Missing or duplicate class names')
        normalized_names = [re.sub(r'[^a-z0-9]', '', name.lower()) for name in names]
        if normalized_names != ['teabag', 'mug']:
            raise ValueError('Expected classes in order: 0: teabag, 1: mug')
        tasks = con.execute('SELECT id, data FROM task WHERE project_id=? ORDER BY id',
                            (project['id'],)).fetchall()
        records, skipped = [], 0
        seen = {}
        for task in tasks:
            annotation = con.execute('''SELECT id, result FROM task_completion
                WHERE task_id=? AND was_cancelled=0
                ORDER BY ground_truth DESC, updated_at DESC, id DESC LIMIT 1''', (task['id'],)).fetchone()
            if annotation is None:
                skipped += 1
                continue
            url = json.loads(task['data'])[field]
            path = unquote(urlparse(url).path)
            if path.startswith('/data/upload/'):
                source = args.ls_dir / 'media' / path.removeprefix('/data/')
            elif not urlparse(url).scheme and Path(path).is_file():
                source = Path(path)
            else:
                raise ValueError(f'Unsupported image URL for task {task["id"]}: {url}')
            if not source.is_file():
                raise ValueError(f'Image missing: {source}')
            lines = []
            for result in json.loads(annotation['result'] or '[]'):
                if result.get('type') != 'rectanglelabels':
                    raise ValueError(f'Unsupported annotation type in task {task["id"]}')
                value = result['value']
                if result.get('image_rotation', 0) or value.get('rotation', 0):
                    raise ValueError(f'Rotated rectangle/image in task {task["id"]}; use an OBB exporter')
                labels = value['rectanglelabels']
                if len(labels) != 1 or labels[0] not in names:
                    raise ValueError(f'Invalid class in task {task["id"]}: {labels}')
                x, y, w, h = (float(value[k]) for k in ('x', 'y', 'width', 'height'))
                if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                    raise ValueError(f'Invalid box in task {task["id"]}')
                x1, y1, x2, y2 = max(0, x), max(0, y), min(100, x+w), min(100, y+h)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f'Box outside image in task {task["id"]}')
                lines.append(f'{names.index(labels[0])} {(x1+x2)/200:.8f} {(y1+y2)/200:.8f} {(x2-x1)/100:.8f} {(y2-y1)/100:.8f}')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest in seen:
                if sorted(lines) != seen[digest]:
                    raise ValueError('Identical images have conflicting annotations')
                skipped += 1
                continue
            seen[digest] = sorted(lines)
            episode_match = re.search(r'episode[-_](\d+)', source.stem, re.IGNORECASE)
            video_match = re.search(r'(file-\d+)_\d+', source.stem)
            episode_group = f'episode-{int(episode_match.group(1)):06d}' if episode_match else None
            video_group = video_match.group(1) if video_match else None
            records.append(dict(task_id=task['id'], annotation_id=annotation['id'],
                                source=str(source), episode_group=episode_group,
                                video_group=video_group, lines=lines, sha256=digest))
    if len(records) < 2:
        raise ValueError('Need at least two annotated images')
    if args.split == 'episode' and any(r['episode_group'] is None for r in records):
        raise ValueError('Episode split requires source filenames containing episode-<index>; use sample first')
    if args.split == 'video' and any(r['video_group'] is None for r in records):
        raise ValueError('Video split requires source filenames containing file-<index>_<part>')
    def split_group(record):
        if args.split == 'episode':
            return record['episode_group']
        if args.split == 'video':
            return record['video_group']
        return str(record['task_id'])

    groups = sorted({split_group(r) for r in records})
    if len(groups) < 2:
        raise ValueError(f'Only one {args.split} group; add more source episodes')
    random.Random(args.seed).shuffle(groups)
    nval = max(1, min(len(groups)-1, round(len(groups)*args.val_fraction)))
    val_groups = set(groups[:nval])
    for record in records:
        group = split_group(record)
        record['split'] = 'val' if group in val_groups else 'train'
    for split in ('train', 'val'):
        classes = {int(line.split()[0]) for r in records if r['split'] == split for line in r['lines']}
        if classes != set(range(len(names))):
            raise ValueError(f'{split} is missing classes; choose a different split/seed or add annotations')
    destination = args.dataset.resolve()
    if destination.exists():
        raise ValueError(f'Destination already exists: {destination}. Reuse it with train/val, or choose --dataset NEW_PATH')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.yolo-export-', dir=destination.parent))
    try:
        for record in records:
            split = record['split']
            source = Path(record['source'])
            for folder in ('images', 'labels'):
                (staging / folder / split).mkdir(parents=True, exist_ok=True)
            stem = str(record['task_id'])
            shutil.copy2(source, staging / 'images' / split / (stem + source.suffix.lower()))
            (staging / 'labels' / split / (stem + '.txt')).write_text('\n'.join(record['lines']) + '\n')
        (staging / 'data.yaml').write_text('path: ' + json.dumps(str(destination)) + '\ntrain: images/train\nval: images/val\nnames: ' + json.dumps(names) + '\n')
        manifest = dict(project=args.project, names=names, seed=args.seed, split=args.split,
                        skipped=skipped, records=records)
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print(f'Exported {len(records)} images; skipped {skipped}; classes: {names}')
    print({s: sum(r['split'] == s for r in records) for s in ('train', 'val')})
    print(f'Dataset: {destination / "data.yaml"}')


def sample(args):
    """Export temporally spread camera frames with episode identity for Label Studio."""
    import cv2
    import numpy as np
    from lerobot.datasets import LeRobotDataset

    if not args.repo_id or not args.root:
        raise ValueError('sample requires --repo-id and --root')
    if args.episodes < 2 or args.frames_per_episode < 1:
        raise ValueError('--episodes must be >= 2 and --frames-per-episode must be >= 1')
    if not (args.root / 'meta' / 'info.json').is_file():
        raise ValueError(f'Local LeRobot dataset not found at {args.root}')
    if args.sample_dir is None:
        raise ValueError('sample requires --sample-dir')
    destination = args.sample_dir.resolve()
    if destination.exists():
        raise ValueError(f'Destination already exists: {destination}; choose a new --sample-dir')

    dataset = LeRobotDataset(args.repo_id, root=args.root, download_videos=False, return_uint8=True)
    image_key = f'observation.images.{args.camera}'
    if image_key not in dataset.features:
        raise ValueError(f'Camera {args.camera!r} is not present in the dataset')
    eligible = [row for row in dataset.meta.episodes
                if int(row['length']) >= args.frames_per_episode]
    if len(eligible) < 2:
        raise ValueError('Need at least two episodes long enough for the requested frame count')

    rng = random.Random(args.seed)
    selected = sorted(rng.sample(eligible, min(args.episodes, len(eligible))),
                      key=lambda row: int(row['episode_index']))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.yolo-samples-', dir=destination.parent))
    manifest = []
    try:
        images_dir = staging / 'images'
        images_dir.mkdir(parents=True)
        for episode in selected:
            episode_index = int(episode['episode_index'])
            start = int(episode['dataset_from_index'])
            length = int(episode['length'])
            for slot in range(args.frames_per_episode):
                bin_start = slot * length // args.frames_per_episode
                bin_end = (slot + 1) * length // args.frames_per_episode
                frame_index = start + rng.randrange(bin_start, bin_end)
                item = dataset[frame_index]
                image = item[image_key]
                if hasattr(image, 'detach'):
                    image = image.detach().cpu().numpy()
                image = np.asarray(image)
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[0] != 3:
                    raise ValueError(f'Frame {frame_index}: expected RGB uint8 image in C×H×W format')
                rgb = np.moveaxis(image, 0, -1)
                filename = f'episode-{episode_index:06d}_frame-{frame_index:08d}.jpg'
                ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                           [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise RuntimeError(f'Could not encode frame {frame_index}')
                (images_dir / filename).write_bytes(encoded.tobytes())
                manifest.append({
                    'filename': f'images/{filename}',
                    'episode_index': episode_index,
                    'frame_index': frame_index,
                    'task': episode['tasks'][0] if episode['tasks'] else '',
                })
        (staging / 'manifest.json').write_text(json.dumps({
            'repo_id': args.repo_id,
            'camera': args.camera,
            'seed': args.seed,
            'episodes_requested': args.episodes,
            'frames_per_episode': args.frames_per_episode,
            'images': manifest,
        }, indent=2))
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    print(f'Exported {len(manifest)} frames from {len(selected)} episodes to {destination}')
    print('Import the images/ folder into Label Studio and keep the original filenames.')
    print(f'Manifest: {destination / "manifest.json"}')


def preview_camera(model, args):
    """Display live detections with OpenCV; release the camera on every exit."""
    import cv2
    import time

    source = args.source or '0'
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    window = 'Tea_bag3 YOLO | Q / Esc: quit'
    opened = False
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open camera/video: {source}')
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        opened = True
        print('Camera preview: press Q or Esc to quit.')
        while True:
            start = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                print('Camera/video ended or frame could not be read.')
                break
            result = model.predict(frame, imgsz=args.imgsz, device=args.device,
                                   conf=args.conf, verbose=False)[0]
            display = result.plot()
            fps = 1 / max(time.perf_counter() - start, 1e-6)
            cv2.putText(display, f'{fps:.1f} FPS', (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        if opened:
            cv2.destroyAllWindows()


def run(args):
    if args.command == 'sample':
        sample(args)
        return
    if args.command in ('prepare', 'all'):
        prepare(args)
    if args.command == 'prepare':
        return
    from ultralytics import YOLO
    common = dict(imgsz=args.imgsz, device=args.device, project=str(args.runs.resolve()))
    data = args.dataset.resolve() / 'data.yaml'
    if args.command not in ('predict', 'camera') and not data.is_file():
        raise ValueError(f'Prepare the dataset first: {data}')
    weights = args.weights
    if args.command in ('train', 'all'):
        model = YOLO(args.model)
        model.train(data=str(data), epochs=args.epochs, batch=args.batch,
                    workers=args.workers, seed=args.seed, patience=args.patience,
                    name='train', **common)
        weights = Path(model.trainer.best)
        print(f'Best weights: {weights}')
    if not weights or not Path(weights).is_file():
        raise ValueError('Pass --weights /path/to/best.pt')
    model = YOLO(str(weights))
    if args.command == 'camera':
        preview_camera(model, args)
        return
    if args.command in ('all', 'train', 'val'):
        metrics = model.val(data=str(data), split='val', batch=args.batch,
                            workers=args.workers, plots=True, name='validation', **common)
        print(json.dumps(metrics.results_dict, indent=2))
        (Path(metrics.save_dir) / 'metrics.json').write_text(json.dumps(metrics.results_dict, indent=2))
    source = args.source or str(args.dataset.resolve() / 'images' / 'val')
    # Stream results to avoid retaining all images/video frames in RAM.
    for _ in model.predict(source=int(source) if source.isdigit() else source,
                           conf=args.conf, save=True, save_txt=True, save_conf=True,
                           stream=True, name='predictions', **common):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['sample', 'prepare', 'train', 'val', 'predict', 'camera', 'all'])
    p.add_argument('--ls-dir', type=Path, default=Path.home()/'.local/share/label-studio')
    p.add_argument('--project', default='Tea_bag3')
    p.add_argument('--dataset', type=Path, default=ROOT/'datasets/Tea_bag3_yolo')
    p.add_argument('--runs', type=Path, default=ROOT/'outputs/Tea_bag3_yolo')
    p.add_argument('--split', choices=['episode', 'video', 'random'], default='episode')
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--weights', type=Path)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='cpu', help='cpu, 0, 0,1, mps, ...')
    p.add_argument('--source', help='Image, directory, video or camera index; defaults to validation images')
    p.add_argument('--conf', type=float, default=0.55)
    p.add_argument('--repo-id', help='LeRobot repository ID for the sample command')
    p.add_argument('--root', type=Path, help='Local LeRobot dataset root for the sample command')
    p.add_argument('--camera', default='front', help='Camera name to export (default: front)')
    p.add_argument('--sample-dir', type=Path, help='New output directory for sampled Label Studio images')
    p.add_argument('--episodes', type=int, default=30, help='Number of episodes to sample')
    p.add_argument('--frames-per-episode', type=int, default=12,
                   help='Evenly spread frames sampled from each selected episode')
    args = p.parse_args()
    if not 0 < args.val_fraction < 1:
        p.error('--val-fraction must be between 0 and 1')
    try:
        run(args)
    except (ValueError, FileNotFoundError, sqlite3.Error) as exc:
        p.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
