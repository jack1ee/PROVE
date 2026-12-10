"""EgoMe paired annotations, frozen features and the paper's procedure split."""

import json
import os
import pickle
import re
from pathlib import Path

import lmdb
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset


HELD_OUT = frozenset((
    "A7", "A8", "AA5", "AAA1", "AAF2", "AAM3", "AAN4", "AC3", "AJ4", "AJ7",
    "AK5", "AK7", "AV2", "AW1_2", "AZ4_2", "N3", "U2_2", "W4", "Y4",
))
PREFIX = re.compile(r"^[TFtf][\uff1a:]\s*")
ERROR_PREFIX = re.compile(r"^[Ff][\uff1a:]\s*")
TOKEN_PUNCTUATION = (",", ":", "!", "_", ";", "-", ".", "?", "/", '"', "\\n", "\\")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def pair_key(key):
    return key[:-4] if key.endswith(("_ego", "_exo")) else key


def paired_keys(ego, exo):
    def index(records):
        keys = {pair_key(key): key for key in records}
        if len(keys) != len(records):
            raise ValueError("Multiple annotations have the same base video identifier.")
        return keys

    left, right = index(ego), index(exo)
    if left.keys() != right.keys():
        raise ValueError(f"Unpaired EgoMe annotations: {len(left.keys() - right.keys())} ego, {len(right.keys() - left.keys())} exo.")
    return [(left[key], right[key]) for key in sorted(left)]


def annotation_paths(config, split):
    source = config.data_path("annotation_dir")
    if split in ("train", "val", "test"):
        return tuple(source / f"{split}_{view}_cap.json" for view in ("Ego", "Exo"))
    derived = config.data_path("split_dir")
    return tuple(derived / f"{split}_{view}.json" for view in ("ego", "exo"))


def procedure(key):
    return pair_key(key).split("-")[1]


def convert_annotations(raw_dir, destination):
    """Convert the official EgoMe schema while preserving every annotated interval."""
    observed = {}
    for split in ("train", "val", "test"):
        raw = load_json(raw_dir / f"{split}.json")["annotations"]
        records = {"Ego": {}, "Exo": {}}
        for filename, annotation in raw.items():
            view = annotation["View"].strip().capitalize()
            name = Path(filename).stem
            if name in records[view]:
                raise ValueError(f"Duplicate annotation identifier {name!r}.")
            steps = sorted(annotation["Fine-level"], key=lambda step: step.get("Step order", 0))
            records[view][name] = {
                "duration": float(annotation["Duration"]),
                "timestamps": [[float(start), float(end)] for start, end in (step["Step timestamp"] for step in steps)],
                "sentences": [str(step["Step discription"]).strip() for step in steps],
            }
        observed[split] = len(paired_keys(records["Ego"], records["Exo"]))
        for view, annotations in records.items():
            save_json(destination / f"{split}_{view}_cap.json", annotations)
    return observed


def prepare_splits(config):
    train = tuple(map(load_json, annotation_paths(config, "train")))
    val = tuple(map(load_json, annotation_paths(config, "val")))
    test = tuple(map(load_json, annotation_paths(config, "test")))
    counts = {"train": len(paired_keys(*train)), "val": len(paired_keys(*val)), "test": len(paired_keys(*test))}
    if counts != {"train": 4777, "val": 997, "test": 2128}:
        raise ValueError(f"Unexpected official split counts: {counts}")

    def select(records, held_out):
        return {key: records[key] for key in sorted(records) if (procedure(key) in HELD_OUT) == held_out}

    train_held_out = tuple(select(records, True) for records in train)
    test_held_out = tuple(select(records, True) for records in test)
    for heldout, official in zip(train_held_out, test_held_out):
        if {pair_key(key) for key in heldout} & {pair_key(key) for key in official}:
            raise ValueError("The held-out partitions share video identifiers.")
    splits = {
        "heldout_train": tuple(select(records, False) for records in train),
        "heldout_val": train_held_out,
        "seen1906": tuple(select(records, False) for records in test),
        "unseen222": test_held_out,
        "unseen719": tuple({**heldout, **official} for heldout, official in zip(train_held_out, test_held_out)),
    }
    expected = {"heldout_train": 4280, "heldout_val": 497, "seen1906": 1906, "unseen222": 222, "unseen719": 719}
    observed = {name: len(paired_keys(*records)) for name, records in splits.items()}
    if observed != expected or {procedure(key) for key in train_held_out[0]} != HELD_OUT:
        raise ValueError(f"Unexpected procedure split counts: {observed}")
    for name, records in splits.items():
        for path, record in zip(annotation_paths(config, name), records):
            save_json(path, record)
    report = {
        "counts": {**counts, **observed},
        "held_out_procedures": sorted(HELD_OUT),
        "unseen719_components": ["heldout_val", "unseen222"],
    }
    save_json(config.data_path("split_dir") / "split_summary.json", report)
    return report


def tokenize(text):
    for token in TOKEN_PUNCTUATION:
        text = text.replace(token, " ")
    return text.lower().split()


class Vocabulary:
    def __init__(self, path, expected_size):
        vocabulary = load_json(path)
        self.words = vocabulary["word_to_ix"]
        self.tokens = vocabulary["ix_to_word"]
        self.unknown = len(self.words)
        if self.unknown != expected_size:
            raise ValueError(f"Expected a vocabulary of {expected_size} entries, got {self.unknown}.")

    def encode(self, caption, limit):
        return torch.tensor([0, *(self.words.get(word, self.unknown) for word in tokenize(caption)[:limit - 2]), 0])

    def decode(self, tokens):
        words = []
        for token in tokens:
            if token == 0:
                break
            words.append(self.tokens.get(str(token), "<unk>"))
        return " ".join(words) + "." if words else ""


class FeatureStore:
    def __init__(self, folder):
        self.folder = folder
        self.pid = None
        self.environment = None
        self.shapes = None

    def __getstate__(self):
        return dict(self.__dict__, pid=None, environment=None, shapes=None)

    def _get(self, key):
        if self.folder is None:
            return None
        if self.pid != os.getpid():
            if self.environment is not None:
                self.environment.close()
            path = self.folder / "features.lmdb"
            self.environment = (
                lmdb.open(str(path), readonly=True, subdir=False, lock=False, readahead=False)
                if path.is_file() else None
            )
            self.pid = os.getpid()
        if self.environment is not None:
            with self.environment.begin() as transaction:
                return transaction.get(key.encode("utf-8"))
        return None

    def visual(self, key):
        value = self._get(key)
        if value is not None:
            if self.shapes is None:
                self.shapes = load_json(self.folder / "shapes.json")
            return np.frombuffer(value, dtype=np.float32).reshape(self.shapes[key])
        return np.load(self.folder / f"{key}.npy", allow_pickle=False)

    def text(self, key):
        value = self._get(key)
        if value is not None:
            return torch.as_tensor(pickle.loads(value)["f"]).float()
        if self.folder is None:
            return None
        path = self.folder / f"{key}.pt"
        if path.is_file():
            return torch.as_tensor(torch.load(path, map_location="cpu")["fine_features"]).float()
        return None


def pseudo_pairs(ego, exo, ego_text, exo_text):
    """Match annotation steps using embedding similarity, time, and order."""
    left, right = len(ego["timestamps"]), len(exo["timestamps"])
    ids = [-1] * left, [-1] * right
    if not left or not right:
        return ids
    centers = [
        np.asarray([(start + end) * 0.5 / max(float(record["duration"]), 1e-6)
                    for start, end in record["timestamps"]], dtype=np.float32)
        for record in (ego, exo)
    ]
    lrank = np.arange(left, dtype=np.float32) / max(1, left - 1)
    rrank = np.arange(right, dtype=np.float32) / max(1, right - 1)
    time_gap = np.abs(centers[0][:, None] - centers[1][None, :])
    order_gap = np.abs(lrank[:, None] - rrank[None, :])
    embeddings = ego_text is not None and exo_text is not None
    if embeddings:
        ltext, rtext = ego_text.numpy(), exo_text.numpy()
        ltext = ltext / np.clip(np.linalg.norm(ltext, axis=1, keepdims=True), 1e-6, None)
        rtext = rtext / np.clip(np.linalg.norm(rtext, axis=1, keepdims=True), 1e-6, None)
        similarity = ltext @ rtext.T
    else:
        ltokens, rtokens = [[set(tokenize(PREFIX.sub("", s))) for s in record["sentences"]] for record in (ego, exo)]
        similarity = np.asarray([
            [len(a & b) / max(1, len(a | b)) for b in rtokens] for a in ltokens
        ], dtype=np.float32)
    cost = 0.05 * time_gap + 0.25 * order_gap
    if embeddings or similarity.max() > 0:
        cost = 1 - np.clip(similarity, -1, 1) + 0.05 * time_gap + 0.25 * order_gap
    ei, xi = linear_sum_assignment(cost)
    next_pair = 0
    for i, j in zip(ei, xi):
        if embeddings and similarity[i, j] < 0.1:
            continue
        ids[0][i] = ids[1][j] = next_pair
        next_pair += 1
    return ids


class EgoMe(Dataset):
    def __init__(self, config, split, use_text=True, use_pseudo=True):
        self.config = config
        self.paths = annotation_paths(config, split)
        self.ego, self.exo = map(load_json, self.paths)
        self.keys = paired_keys(self.ego, self.exo)
        self.vocabulary = Vocabulary(config.vocabulary_path, config.vocab_size)
        self.visual = [FeatureStore(config.data_path(f"{view}_feature_dir")) for view in ("ego", "exo")]
        self.text = [FeatureStore(config.data_path(f"{view}_text_dir") if use_text else None) for view in ("ego", "exo")]
        self.use_pseudo = use_pseudo

    def __len__(self):
        return len(self.keys)

    def _features(self, view, key):
        features = self.visual[view].visual(key)
        if features.ndim == 1:
            features = features[None, :]
        if features.ndim != 2 or features.shape[1] != self.config.feature_dim or not len(features):
            raise ValueError(f"Unexpected clip feature shape for {key}: {features.shape}")
        features = features[::self.config.feature_stride]
        limit = self.config.feature_length
        if len(features) > limit:
            features = features[(np.arange(limit) * (len(features) / limit)).astype(int)]
        return features

    def _target(self, annotation, indices, text, pairs, is_error=False):
        duration = float(annotation["duration"])
        if duration <= 0:
            raise ValueError("Video duration must be positive.")
        boxes = torch.tensor([
            [(start + end) / (2 * duration), (end - start) / duration]
            for start, end in (annotation["timestamps"][i] for i in indices)
        ], dtype=torch.float32).reshape(-1, 2)
        raw = [annotation["sentences"][i] for i in indices]
        captions = [PREFIX.sub("", sentence).strip() for sentence in raw] if is_error else raw
        return {
            "boxes": boxes,
            "labels": torch.zeros(len(indices), dtype=torch.long),
            "caption_label": [self.vocabulary.encode(sentence, self.config.max_caption_len) for sentence in captions],
            "mimic_fine_label": torch.tensor(
                [int(not (is_error and ERROR_PREFIX.match(sentence))) for sentence in raw], dtype=torch.float32,
            ),
            "mimic_overall_label": torch.tensor([float(not is_error)]),
            "text_embed": text[list(indices)] if text is not None else None,
            "pair_step_id": torch.tensor([pairs[i] for i in indices], dtype=torch.long),
        }

    def __getitem__(self, index):
        ego_key, exo_key = self.keys[index]
        ego, exo = self.ego[ego_key], self.exo[exo_key]
        ego_text, exo_text = [store.text(key) for store, key in zip(self.text, (ego_key, exo_key))]
        ego_count, exo_count = len(ego["timestamps"]), len(exo["timestamps"])
        if ego_text is not None and ego_text.shape != (ego_count, self.config.text_dim):
            ego_text = None
        if exo_text is not None and exo_text.shape != (exo_count, self.config.text_dim):
            exo_text = None
        exo_indices = range(exo_count)
        if self.use_pseudo:
            ego_pairs, exo_pairs = pseudo_pairs(ego, exo, ego_text, exo_text)
            by_pair = {pair: i for i, pair in enumerate(exo_pairs) if pair >= 0}
            matches = [(i, by_pair[pair], pair) for i, pair in enumerate(ego_pairs) if pair >= 0]
            # Preserve the paired Exo annotation sampling used by the paper's data loader.
            if len(matches) > 10:
                sampled = np.sort(np.random.choice(len(matches), 10, replace=False))
                matches = [matches[i] for i in sampled]
            exo_indices = [j for _, j, _ in matches]
            remap = {pair: i for i, (_, _, pair) in enumerate(matches)}
            ego_pairs = [remap.get(pair, -1) for pair in ego_pairs]
            exo_pairs = [remap.get(pair, -1) for pair in exo_pairs]
        else:
            ego_pairs, exo_pairs = [-1] * ego_count, [-1] * exo_count
        return (
            ego_key, exo_key, self._features(0, ego_key), self._features(1, exo_key),
            float(ego["duration"]), float(exo["duration"]),
            self._target(ego, range(ego_count), ego_text, ego_pairs, "FALSE" in ego_key.upper()),
            self._target(exo, exo_indices, exo_text, exo_pairs),
        )

    def collate(self, samples):
        ego_keys, exo_keys, ego, exo, durations, exo_durations, targets, exo_targets = zip(*samples)

        def pad(features):
            tensor = torch.zeros(len(features), self.config.feature_length, self.config.feature_dim)
            mask = torch.zeros(tensor.shape[:2], dtype=torch.bool)
            for i, values in enumerate(features):
                tensor[i, :len(values)] = torch.from_numpy(values.copy())
                mask[i, :len(values)] = True
            return tensor, mask

        ego_tensor, ego_mask = pad(ego)
        exo_tensor, exo_mask = pad(exo)
        return {
            "video_tensor": ego_tensor, "video_mask": ego_mask,
            "video_length": torch.tensor(list(zip(map(len, ego), durations)), dtype=torch.float32),
            "video_tensor_exo": exo_tensor, "video_mask_exo": exo_mask,
            "duration_exo": torch.tensor(exo_durations),
            "video_key": ego_keys, "video_key_exo": exo_keys,
            "video_target": targets, "video_target_exo": exo_targets,
        }


def make_loader(dataset, batch_size, workers=0, shuffle=False, device="cpu"):
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=workers, shuffle=shuffle,
        collate_fn=dataset.collate, pin_memory=torch.device(device).type == "cuda",
    )


def move_batch(batch, device):
    result = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    for key in ("video_target", "video_target_exo"):
        if key in batch:
            result[key] = [
                {name: value.to(device) if torch.is_tensor(value) else value for name, value in target.items()}
                for target in batch[key]
            ]
    return result
