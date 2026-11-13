"""
Copyright (C) 2021 Event-driven Perception for Robotics
Author: Gaurvi Goyal

Refactor by: @mc-cat-tty

Convert E-H3.6M dataset to generic events surface representation
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional
import re

import cv2, os, contextlib, threading
import numpy as np
from tqdm import tqdm
from multiprocessing import Manager, Pool, cpu_count
from functools import partial

from datasets.utils.parsing import import_yarp_skeleton_data, batchIterator
from datasets.utils.export import ensure_location, str2bool, get_movenet_keypoints, get_center, get_torso_length
from datasets.utils.surface_interface import SurfaceInterface
from bimvee.importIitYarp import importIitYarp as import_dvs
import bimvee.importIitYarp as iit_yarp

SEQUENCE_GT_FILENAME_PREFIX = r"gt_poses_"
SEQUENCE_GT_FILENAME_FORMAT = SEQUENCE_GT_FILENAME_PREFIX + "{sequence_name}.json"
SEQUENCE_GT_FILENAME_RE = re.compile(SEQUENCE_GT_FILENAME_PREFIX + r"(\w+)\.json")

SurfaceClass: type[SurfaceInterface]|None = None

### Some facility objects and functions to collect output from parallel processes and write it to stdout from the main process ###
_log_queue = None

def _drain_logs(queue):
    while (line := queue.get()) is not None:
        tqdm.write(line)

class QueueWriter:
    """File-like stdout/stderr replacement that forwards each complete line to the parent process."""

    def __init__(self, queue):
        self.queue = queue
        self.pending = ''

    def write(self, text):
        self.pending += text
        *lines, self.pending = self.pending.split('\n')
        for line in lines:
            self.queue.put(line)
        return len(text)

    def flush(self):
        if self.pending:
            self.queue.put(self.pending)
            self.pending = ''
### End of output collection facility ###


# Bones between the MoveNet keypoints: head, l/r shoulder, l/r elbow, l/r wrist, l/r hip, l/r knee, l/r ankle
MOVENET_BONES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8),
                 (7, 9), (9, 11), (8, 10), (10, 12)]


def draw_skeleton(frame, keypoints):
    """Return a BGR copy of the grayscale frame with the normalized MoveNet keypoints and their bones drawn on it."""
    img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    h, w = frame.shape
    kps = np.reshape(keypoints, [-1, 3])
    # Points with placeholder or non-finite values (e.g. missing GT) are not drawn
    valid = [bool(np.all(np.isfinite(k[:2])) and np.all(np.abs(k[:2]) < 10)) for k in kps]
    pts = [(int(round(k[0] * w)), int(round(k[1] * h))) if v else None for k, v in zip(kps, valid)]
    for a, b in MOVENET_BONES:
        if a < len(pts) and b < len(pts) and pts[a] is not None and pts[b] is not None:
            cv2.line(img, pts[a], pts[b], (0, 255, 0), 1, cv2.LINE_AA)
    for p in pts:
        if p is not None:
            cv2.circle(img, p, 3, (0, 0, 255), -1, cv2.LINE_AA)
    return img


def export_to_surf(dvs_dir: Path, skeleton_file: Path, output_path: Path, inspect_path: Optional[Path], args):
    skip = 1 if args.skip_image is None else args.skip_image + 1
    action_name = dvs_dir.parent.name

    data_vicon = import_yarp_skeleton_data(skeleton_file, multi_channel=True)
    data_dvs = import_dvs(filePathOrName=str(dvs_dir))
    data_dvs['data']['left']['dvs']['ts'] /= args.ts_scaler
    iterator = batchIterator(data_dvs['data']['left']['dvs'], data_vicon)
    
    if not (isinstance(SurfaceClass, type) and issubclass(SurfaceClass, SurfaceInterface)):
        raise TypeError("SurfaceClass not defined or not a subcalss of SurfaceInterface, choose a surface that implements SurfaceInterface")
   
    surf = SurfaceClass()
    surf.build_surface(**SurfaceClass.surf_params_adaptr(args))
    need_frame = args.write_images or args.write_video or args.show or inspect_path is not None

    poses_movenet = []
    if args.write_video:
        video_out = cv2.VideoWriter(str(output_path / f'{action_name}.mp4'), cv2.VideoWriter_fourcc(*'avc1'),
                                    args.fps, (args.frame_width, args.frame_height))

    for fi, (events, pose, batch_size) in enumerate(iterator):
        if need_frame:
            for ei in range(batch_size):
                surf.update_surface(x=int(events['x'][ei]), y=int(events['y'][ei]))

        if fi < 2:  # Almost empty images, not beneficial for training
            kps_old = get_movenet_keypoints(pose, args.frame_height, args.frame_width)
            continue

        if fi % skip != 0:
            continue

        if need_frame: frame = surf.as_frame
        sample_anno = {}
        sample_anno['img_name'] = f'{action_name}_{str(fi).zfill(5)}.jpg'
        sample_anno['ts'] = pose['ts']
        sample_anno['keypoints'] = get_movenet_keypoints(pose, args.frame_height, args.frame_width,
                                                         upperbody=args.upperbody)
        sample_anno['center'] = get_center(sample_anno['keypoints'], args.frame_height, args.frame_width)
        sample_anno['torso_size'] = get_torso_length(pose, args.frame_height, args.frame_width)
        sample_anno['keypoints_prev'] = kps_old
        sample_anno['original_sample'] = action_name

        if need_frame: frame = cv2.GaussianBlur(frame, (args.gauss_kernel, args.gauss_kernel), 0)
        if args.write_images:
            cv2.imwrite(str(output_path / sample_anno['img_name']), frame)
        if inspect_path is not None and len(poses_movenet) % args.inspect_every == 0:
            cv2.imwrite(str(inspect_path / sample_anno['img_name']), draw_skeleton(frame, sample_anno['keypoints']))
        if args.show:
            keypoints = np.reshape(sample_anno['keypoints'], [-1, 3])
            h, w = frame.shape
            for keypoint in keypoints:
                frame = cv2.circle(frame, [int(keypoint[0] * w), int(keypoint[1] * h)], 1, (255, 0, 0), 2)
            frame = cv2.circle(frame, [int(sample_anno['center'][0] * w), int(sample_anno['center'][1] * h)], 1,
                               (255, 0, 0), 4)
            cv2.imshow('', frame)
            cv2.waitKey(1)
        if args.write_video:
            video_out.write(frame)
        poses_movenet.append(sample_anno)

        kps_old = sample_anno['keypoints']

    if args.write_video:
        video_out.release()

    return poses_movenet


def skeleton_in_frame(keypoints) -> bool:
    """True if all the normalized (x, y) keypoints lie within the frame, i.e. in [0, 1]."""
    xy = np.reshape(keypoints, [-1, 3])[:, :2]
    return bool(np.all(np.isfinite(xy)) and np.all((xy >= 0) & (xy <= 1)))


def write_gt_pose(args, output_dir_path: Path, sequence_name: str, poses_movenet: list):
    if not args.write_annotation or sequence_name is None: return

    n_outside = sum(not skeleton_in_frame(p['keypoints']) for p in poses_movenet)
    if n_outside:
        tqdm.write(f"Warning: {sequence_name}: {n_outside}/{len(poses_movenet)} samples "
                   f"have a skeleton outside the frame")

    output_filename = SEQUENCE_GT_FILENAME_FORMAT.format(sequence_name=sequence_name)
    tmp_output_file_path = output_dir_path / f"tmp_{output_filename}"
    output_file_path = output_dir_path / output_filename
    tmp_output_file_path.write_text(json.dumps(poses_movenet, ensure_ascii=False))
    tmp_output_file_path.replace(output_file_path)

def processed_sequences(output_dir_path: Path):
    dir_files = filter(lambda f: f.is_file(), output_dir_path.glob(f"{SEQUENCE_GT_FILENAME_PREFIX}*"))
    filenames_match = map(lambda filename: SEQUENCE_GT_FILENAME_RE.fullmatch(filename.name), dir_files)
    sequences = set(m.group(1) for m in filenames_match if m is not None)
    return sequences

def convert_seq_to_surf(args, already_done, output_path_images, output_path_inspect, sample):
    writer = QueueWriter(_log_queue)
    with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
        poses, msg = _convert_seq_to_surf(args, already_done, output_path_images, output_path_inspect, sample)
    writer.flush()
    return sample, poses, msg


def _convert_seq_to_surf(args, already_done, output_path_images, output_path_inspect, sample):
    cam = sample[3]  # sequence folders are named cam<C>_S<N>_<Action>
    dvs_dir = args.input_folder / sample / 'ch0dvs'
    skeleton_file = args.input_folder / sample / f'ch0GT50Hzskeleton' / 'data.log'

    if sample in already_done:
        return None, f'Skipping: {sample} (already processed)'
    
    if not dvs_dir.exists():
        return None, f'Skipping: {dvs_dir} does not exist'
    
    if not skeleton_file.exists():
        return None, f'Skipping: {skeleton_file} does not exist'

    poses = export_to_surf(dvs_dir, skeleton_file, output_path_images, output_path_inspect, args)
    return poses, f"Done {sample}"

def init_convert_seq_to_ros(queue):
    global _log_queue
    _log_queue = queue
    iit_yarp.tqdm = partial(tqdm, disable=True)


def parse_args(argParser: argparse.ArgumentParser):
    p = argParser
    p.add_argument('--gauss_kernel', default=7, type=int, help="Size of the gaussian kernel to add blur during surface post-processing.")
    p.add_argument('--input_folder', type=Path, required=True,
                   help='folder with the YARP sequences (one cam<C>_S<N>_<Action> folder each)')
    p.add_argument('--output_folder', type=Path, required=True,
                   help='folder where the frames and annotations are written (training/ or tester/ sub-folders)')
    p.add_argument('--subfolder', default=None, type=str,
                   help='sub-folder of --output_folder where frames and annotations are saved '
                        '(default: training, or tester in --dev mode)')
    p.add_argument('--sequences', nargs='+', default=None, type=str,
                   help='sequence folders to process (default: all the sub-folders of --input_folder)')
    p.add_argument('--skip_image', default=None, type=int, help='number of frames to skip between two samples')
    p.add_argument('--skip_sequences', nargs='+', default=[], type=str,
                   help='sequence folders to leave out')
    p.add_argument('--inspect_every', default=None, type=int,
                   help='save one exported frame every N, with the GT skeleton superimposed, in a dedicated '
                        'folder (h36m_<SURF>_inspect) for visual inspection')
    p.add_argument('--from_scratch', type=str2bool, nargs='?', const=True, default=False,
                   help='write the annotation file from scratch')
    p.add_argument('--write_annotation', type=str2bool, nargs='?', const=True, default=False,
                   help='write the annotation file')
    p.add_argument('--write_images', type=str2bool, nargs='?', const=True, default=False, help='save images')
    p.add_argument('--write_video', type=str2bool, nargs='?', const=True, default=False, help='save video')
    p.add_argument('--fps', default=50, type=int)
    p.add_argument('--dev', type=str2bool, nargs='?', const=True, default=False,
                   help='dev mode: write to tester/ and stop after the first sequence')
    p.add_argument('--show', action='store_true',
                   help='display the frames with the keypoints (needs a graphical display)')
    p.add_argument('--ts_scaler', default=1.0, type=float)
    p.add_argument('--upperbody', type=str2bool, nargs='?', const=True, default=False,
                   help='create annotation for upperbody only')
    return p.parse_args()


def run_conversion(surfaceClass: type[SurfaceInterface], argParser: argparse.ArgumentParser):
    global SurfaceClass
    SurfaceClass = surfaceClass

    args = parse_args(argParser)

    if not args.input_folder.is_dir():
        sys.exit(f"Input folder {args.input_folder} does not exist")

    if args.dev:
        subfolder, suffix = 'tester', ''
    else:
        subfolder, suffix = 'training', '_upper' if args.upperbody else ''
    if args.subfolder is not None:
        subfolder = args.subfolder

    output_path_images = (args.output_folder / subfolder / f'h36m_{surfaceClass.surface_name}{suffix}').resolve()
    output_path_anno = (args.output_folder / subfolder / f'h36m_anno{suffix}').resolve()
    ensure_location(str(output_path_images))
    ensure_location(str(output_path_anno))

    output_path_inspect = None
    if args.inspect_every:
        if args.inspect_every < 1:
            sys.exit('--inspect_every must be a positive integer')
        output_path_inspect = (args.output_folder / subfolder / f'h36m_{surfaceClass.surface_name}_inspect{suffix}').resolve()
        ensure_location(str(output_path_inspect))


    sequences = args.sequences
    if sequences is None:
        sequences = sorted(d.name for d in args.input_folder.iterdir() if d.is_dir())
    unknown = set(args.skip_sequences) - set(sequences)
    if unknown:
        print(f"Warning: --skip_sequences names not among the sequences to process: {sorted(unknown)}")
    sequences = [s for s in sequences if s not in set(args.skip_sequences)]
    if args.dev:
        sequences = sequences[:1]
    if not sequences:
        sys.exit('No sequence left to process')

    already_done = processed_sequences(output_path_anno)
    if args.from_scratch:
        for f in output_path_anno.glob(f"{SEQUENCE_GT_FILENAME_PREFIX}*"):
            if SEQUENCE_GT_FILENAME_RE.fullmatch(f.name): f.unlink()
        already_done = set()
    print("Skipping already done sequences: " + str(already_done))

    # The sequences list is final here: the number of workers depends on it
    workers = int(cpu_count()*1.5)
    workers = min(workers, len(sequences))
    print(f"Spawning {workers} workers...")
    with Manager() as manager:
        log_queue = manager.Queue()
        log_reader = threading.Thread(target=_drain_logs, args=(log_queue,), daemon=True)
        log_reader.start()
        with Pool(workers, initializer=init_convert_seq_to_ros, initargs=(log_queue,)) as p:
            for seq_name, poses, msg in tqdm(p.imap_unordered(partial(convert_seq_to_surf, args, already_done, output_path_images, output_path_inspect), sequences), total=len(sequences), unit='sequence'):
                if poses is not None: write_gt_pose(args, output_path_anno, seq_name, poses)
                if msg: tqdm.write(msg)
        log_queue.put(None)
        log_reader.join()
    
    print("If you are happy with the generated sequences, merge them in a single JSON file with merge_annotations.py")
    print(f"\tHere is the command ready for use: python -m datasets.h36m.merge_annotations --annotations_folder {output_path_anno}")

