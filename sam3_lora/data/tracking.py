"""Two consecutive annotated COCO frames, paired by video and instance identity."""

from collections import defaultdict

import torch
from torch.utils.data import Dataset

from .bridge import collate_samples


class TrackingPairs(Dataset):
    def __init__(self, frames):
        self.frames = frames
        self.pairs = []
        videos = defaultdict(dict)
        objects = []
        has_crowd = set()
        for index, image_id in enumerate(frames.image_ids):
            image = frames.images[image_id]
            video, frame = image.get("video_id"), image.get("frame_id")
            if type(video) is not int or type(frame) is not int:
                raise ValueError(f"Image {image_id} needs integer video_id and frame_id")
            if frame in videos[video]:
                raise ValueError(f"Duplicate frame_id {frame} in video {video}")
            videos[video][frame] = index
            tracks = {}
            for obj, ann in enumerate(frames.img_to_anns[image_id]):
                if ann.get("iscrowd"):
                    has_crowd.add(index)
                    continue
                track = ann.get("track_id")
                if type(track) is not int or not ann.get("segmentation"):
                    raise ValueError(f"Image {image_id} needs track_id and segmentation per object")
                if track in tracks:
                    raise ValueError(f"Duplicate track_id {track} in image {image_id}")
                tracks[track] = obj
            objects.append(tracks)

        for sequence in videos.values():
            for frame, ref in sorted(sequence.items()):
                cur = sequence.get(frame + 1)
                if cur is None:
                    continue
                for track, ref_obj in objects[ref].items():
                    cur_obj = objects[cur].get(track)
                    if cur_obj is not None or cur not in has_crowd:
                        self.pairs.append((ref, cur, ref_obj, cur_obj))
        if not self.pairs:
            raise ValueError("Tracker training needs consecutive frames with a reference mask")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        ref, cur, ref_obj, cur_obj = self.pairs[index]
        reference, current = self.frames[ref], self.frames[cur]
        seed = reference.objects[ref_obj].segment
        if not seed.any():
            raise ValueError(f"Empty reference mask in image {reference.source_id}")
        target = torch.zeros_like(seed) if cur_obj is None else current.objects[cur_obj].segment
        return reference.image, seed, current, target


def collate_tracking_pairs(pairs, *, with_detector=False):
    references, seeds, current, targets = zip(*pairs)
    batch = collate_samples(current) if with_detector else {}
    batch["reference"] = torch.stack(references)
    batch["seed_mask"] = torch.stack(seeds).unsqueeze(1)
    if not with_detector:
        batch["current"] = torch.stack([sample.image for sample in current])
    batch["target_mask"] = torch.stack(targets).unsqueeze(1)
    return batch
