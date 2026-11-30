"""Model merging: task arithmetic and MagMax.

Fine-tuning on a small region buys target-region accuracy and pays for it in
catastrophic forgetting. In the technical note's cross-region evaluation, full
fine-tuning on Chiquitania samples dropped India pixel IoU from 96.0% to 0.1%.
Merging the fine-tuned weights back toward the base model recovers most of that:
MagMax scored best on Kenya (65.9%) and India (43.4%) while keeping 79.2% on the
target region, versus 84.4% for full fine-tuning.

Two operations:

**Task arithmetic** (Ilharco et al. 2022). A task vector is the weight delta
``theta_finetuned - theta_reference``. Vectors add, negate and scale, so
capabilities can be combined or removed without retraining.

**MagMax** (Marczak et al. 2024). Every model in a fine-tuning sequence gets a
task vector measured from the same pretrained starting point ``theta_0``. The
merge keeps, for each weight, the entry with the largest magnitude across those
vectors, and adds the result back to ``theta_0``.

The choice of ``theta_0`` decides what MagMax does:

* ``pretrained="imagenet"`` (or a checkpoint path) is the paper's setup. The
  base model and every fine-tuned model each have a task vector measured from
  the ImageNet encoder that the base was trained from. One fine-tuned
  checkpoint is then enough: each weight comes from whichever of the base and
  the fine-tuned model moved farther from ImageNet.
* ``pretrained=None`` measures task vectors from the base checkpoint. That
  needs two or more fine-tuned checkpoints to choose between. With one
  checkpoint the base has a zero vector, the fine-tuned model always wins, and
  the output is the fine-tuned checkpoint.

The decoder and segmentation head have no pretrained starting point, because
they are initialized at random and the initial values are not saved. Those
tensors are always merged relative to the base checkpoint.

The experiment code this is derived from called a ``src.task_vectors`` module
that was never committed, so the notebook could not be run. This is a standalone
implementation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .lora import fold_lora_state_dict, has_lora

StateDict = Dict[str, torch.Tensor]


def load_state_dict(path: str | Path) -> StateDict:
    """Load a state dict from a Lightning checkpoint or a bare .pth."""
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not contain a state dict")
    state = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
    if has_lora(state):
        hp = obj.get("hyper_parameters", {}) if isinstance(obj, dict) else {}
        if "lora_alpha" not in hp or "lora_rank" not in hp:
            raise ValueError(
                f"{path} holds LoRA adapters but no lora_alpha/lora_rank "
                "hyperparameters, so they cannot be folded into the base weights."
            )
        state = fold_lora_state_dict(state, hp["lora_alpha"] / hp["lora_rank"])
        print(f"[merge] folded LoRA adapters in {path}")
    return state


def _mergeable_keys(base: StateDict, other: StateDict) -> List[str]:
    """Float tensors present in both with matching shapes.

    Integer buffers (``num_batches_tracked`` and friends) are excluded: taking
    differences of them is meaningless and silently corrupts BatchNorm state.
    """
    keys = []
    for k, v in base.items():
        if k not in other:
            continue
        if not torch.is_floating_point(v):
            continue
        if other[k].shape != v.shape:
            continue
        keys.append(k)
    return keys


class TaskVector:
    """The weight delta between a fine-tuned checkpoint and its base."""

    def __init__(
        self,
        base_path: Optional[str | Path] = None,
        finetuned_path: Optional[str | Path] = None,
        vector: Optional[StateDict] = None,
    ) -> None:
        if vector is not None:
            self.vector = vector
            return
        if base_path is None or finetuned_path is None:
            raise ValueError("provide either `vector` or both checkpoint paths")

        base = load_state_dict(base_path)
        finetuned = load_state_dict(finetuned_path)
        keys = _mergeable_keys(base, finetuned)
        if not keys:
            raise ValueError(
                f"no comparable float tensors between {base_path} and {finetuned_path}"
            )
        self.vector = {k: (finetuned[k] - base[k]).float() for k in keys}

    def __add__(self, other: "TaskVector | int") -> "TaskVector":
        if isinstance(other, int) and other == 0:  # supports sum([...])
            return self
        merged: StateDict = {}
        for k, v in self.vector.items():
            if k in other.vector and other.vector[k].shape == v.shape:
                merged[k] = v + other.vector[k]
            else:
                merged[k] = v.clone()
        for k, v in other.vector.items():
            merged.setdefault(k, v.clone())
        return TaskVector(vector=merged)

    __radd__ = __add__

    def __neg__(self) -> "TaskVector":
        return TaskVector(vector={k: -v for k, v in self.vector.items()})

    def __mul__(self, scalar: float) -> "TaskVector":
        return TaskVector(vector={k: v * float(scalar) for k, v in self.vector.items()})

    __rmul__ = __mul__

    def norm(self) -> float:
        return float(torch.sqrt(sum((v.double() ** 2).sum() for v in self.vector.values())))

    def apply_to(self, base_path: str | Path, scaling_coef: float = 1.0) -> StateDict:
        """Return ``base + scaling_coef * vector`` as a state dict."""
        base = load_state_dict(base_path)
        out = {k: v.clone() for k, v in base.items()}
        applied = 0
        for k, delta in self.vector.items():
            if k in out and out[k].shape == delta.shape:
                out[k] = out[k] + scaling_coef * delta.to(out[k].dtype)
                applied += 1
        if applied == 0:
            raise ValueError(f"task vector shares no keys with {base_path}")
        print(f"[merge] applied {applied} tensor deltas at scaling_coef={scaling_coef}")
        return out


def magmax(task_vectors: Sequence[TaskVector]) -> TaskVector:
    """Element-wise maximum-magnitude selection across task vectors."""
    if not task_vectors:
        raise ValueError("magmax needs at least one task vector")
    if len(task_vectors) == 1:
        return task_vectors[0]

    merged: StateDict = {}
    for tv in task_vectors:
        for k, v in tv.vector.items():
            current = merged.get(k)
            if current is None:
                merged[k] = v.clone()
            elif current.shape == v.shape:
                take = v.abs() > current.abs()
                merged[k] = torch.where(take, v, current)
    return TaskVector(vector=merged)


def _check_same_architecture(base: StateDict, other: StateDict, path: str | Path) -> None:
    """Refuse to merge checkpoints whose float tensors do not line up.

    Skipping the tensors that differ would write a checkpoint that is part
    base and part fine-tuned with no record of which part is which.
    """
    missing = [k for k, v in base.items()
               if torch.is_floating_point(v) and k not in other]
    reshaped = [k for k, v in base.items()
                if k in other and other[k].shape != v.shape]
    if missing or reshaped:
        example = (missing or reshaped)[0]
        raise ValueError(
            f"{path} does not have the same architecture as the base checkpoint: "
            f"{len(missing)} tensor(s) missing, {len(reshaped)} with a different "
            f"shape (first: {example}). Merge only checkpoints fine-tuned from "
            "this base."
        )


def pretrained_reference(pretrained: str | Path, base_path: str | Path) -> StateDict:
    """The pretrained starting point ``theta_0`` as a state dict.

    Args:
        pretrained: ``"imagenet"`` rebuilds the ImageNet encoder the base was
            trained from, using the backbone and channel count stored in the
            base checkpoint. Anything else is read as a checkpoint path: a
            Lightning checkpoint, or a bare encoder ``.pth``.
        base_path: The base checkpoint, used for its hyperparameters and keys.
    """
    base = load_state_dict(base_path)
    if str(pretrained).lower() == "imagenet":
        hp = model_hparams(base_path)
        if "backbone" not in hp or "in_channels" not in hp:
            raise ValueError(
                f"{base_path} stores no backbone/in_channels hyperparameters, so "
                "the ImageNet encoder cannot be rebuilt. Pass a checkpoint path "
                "to `pretrained` instead."
            )
        import segmentation_models_pytorch as smp

        # get_encoder adapts the 3-channel stem to in_channels the same way
        # smp.Unet did when the base model was created.
        encoder = smp.encoders.get_encoder(
            hp["backbone"], in_channels=hp["in_channels"], weights="imagenet"
        )
        raw = dict(encoder.state_dict())
    else:
        raw = load_state_dict(pretrained)

    for prefix in ("", "model.encoder.", "model."):
        reference = {
            prefix + k: v for k, v in raw.items()
            if prefix + k in base and torch.is_floating_point(v)
            and base[prefix + k].shape == v.shape
        }
        if reference:
            return reference
    raise ValueError(
        f"pretrained weights {pretrained} share no tensors with {base_path}"
    )


def merge_checkpoints(
    base: str | Path,
    finetuned: Iterable[str | Path],
    method: str = "magmax",
    scaling_coef: float = 1.0,
    pretrained: Optional[str | Path] = None,
) -> StateDict:
    """Merge one or more fine-tuned checkpoints with a base checkpoint.

    Args:
        base: The checkpoint the fine-tuned ones started from.
        finetuned: One or more checkpoints fine-tuned from ``base``.
        method: ``magmax`` keeps the largest-magnitude task-vector entry per
            weight. ``sum`` adds the task vectors.
        scaling_coef: Scale applied to the merged task vector before it is
            added to the reference weights.
        pretrained: ``None``, ``"imagenet"`` or a checkpoint path. See the
            module docstring. With a pretrained reference the base model has a
            task vector of its own and takes part in the merge.

    Returns:
        The merged state dict, with the same keys as the base checkpoint.
    """
    if method not in ("magmax", "sum"):
        raise ValueError(f"method must be 'magmax' or 'sum', got {method!r}")
    finetuned = list(finetuned)
    if not finetuned:
        raise ValueError("merge needs at least one fine-tuned checkpoint")

    base_state = load_state_dict(base)
    tuned_states = []
    for path in finetuned:
        state = load_state_dict(path)
        _check_same_architecture(base_state, state, path)
        tuned_states.append(state)

    reference = pretrained_reference(pretrained, base) if pretrained else {}
    if not reference and len(tuned_states) == 1 and scaling_coef == 1.0:
        print(
            "[merge] WARNING: one fine-tuned checkpoint at scaling_coef=1.0 with "
            "no pretrained reference reproduces that checkpoint exactly. Pass "
            "pretrained='imagenet' for MagMax against the base model, two or "
            "more fine-tuned checkpoints, or scaling_coef < 1."
        )

    names = ["base"] + [Path(p).name for p in finetuned]
    won = [0] * len(names)
    merged: StateDict = {}
    for key, base_value in base_state.items():
        if not torch.is_floating_point(base_value):
            # Integer buffers (num_batches_tracked) are counters. A difference
            # of counters is not a weight delta, so the base value is kept.
            merged[key] = base_value.clone()
            continue

        if key in reference:
            origin = reference[key].to(base_value.dtype)
            candidates = [(0, base_value - origin)]
        else:
            origin = base_value
            candidates = []
        candidates += [
            (i + 1, state[key].to(base_value.dtype) - origin)
            for i, state in enumerate(tuned_states)
        ]

        if method == "sum":
            delta = sum(vector for _, vector in candidates)
        else:
            delta = candidates[0][1]
            winner = torch.full(delta.shape, candidates[0][0], dtype=torch.long)
            for index, vector in candidates[1:]:
                take = vector.abs() > delta.abs()
                delta = torch.where(take, vector, delta)
                winner[take] = index
            for index in range(len(names)):
                won[index] += int((winner == index).sum())

        value = origin + scaling_coef * delta
        if key.endswith("running_var"):
            # A BatchNorm variance below zero turns every activation into NaN.
            value = value.clamp_min(1e-5)
        merged[key] = value

    covered = sum(v.numel() for k, v in base_state.items() if k in reference)
    total = sum(v.numel() for v in base_state.values() if torch.is_floating_point(v))
    print(
        f"[merge] method={method} scaling_coef={scaling_coef} "
        f"pretrained={pretrained or 'none (task vectors measured from base)'}"
    )
    if reference:
        print(
            f"[merge] pretrained reference covers {covered / total:.1%} of the "
            "weights; the rest are merged relative to the base checkpoint"
        )
    if method == "magmax" and sum(won):
        shares = ", ".join(
            f"{name} {count / sum(won):.1%}" for name, count in zip(names, won)
        )
        print(f"[merge] weights taken from: {shares}")
    return merged


# Fine-tuning-only hyperparameters. Stripped on save so the output loads into
# the plain segmentation task (``ftw inference``) rather than only FineTuneTask.
_FINETUNE_HPARAMS = {
    "pretrained_ckpt", "strategy", "optimizer", "lora_rank", "lora_alpha",
    "lora_dropout", "upgd_weight_decay", "upgd_beta_utility", "upgd_sigma",
}


def model_hparams(path: str | Path) -> dict:
    """The architecture hyperparameters of a checkpoint, minus fine-tuning ones."""
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    hp = obj.get("hyper_parameters", {}) if isinstance(obj, dict) else {}
    return {k: v for k, v in dict(hp).items() if k not in _FINETUNE_HPARAMS}


def save_state_dict(
    state: StateDict,
    path: str | Path,
    hparams: Optional[dict] = None,
    provenance: Optional[dict] = None,
) -> None:
    """Write a state dict as a Lightning-loadable checkpoint.

    The file holds the weights and the hyperparameters and nothing else. A
    training checkpoint also stores optimizer state, which for AdamW with
    amsgrad is three more copies of every weight, so the output is about a
    quarter of the size of the checkpoint it was merged from. That is expected.

    Args:
        state: The weights.
        path: Output path.
        hparams: Architecture hyperparameters (see :func:`model_hparams`).
            Without them ``load_from_checkpoint`` builds the task's default
            architecture and the load fails on shape mismatches.
        provenance: Optional record of how the weights were produced, stored
            under the ``trazo_merge`` key.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not hparams:
        print(
            "[merge] WARNING: no hyperparameters to store. The output will not "
            "load with load_from_checkpoint or `ftw inference run`."
        )
    ckpt = {"state_dict": state, "pytorch-lightning_version": "2.0.0"}
    if hparams:
        ckpt["hyper_parameters"] = hparams
    if provenance:
        ckpt["trazo_merge"] = provenance
    torch.save(ckpt, path)
    size_mb = path.stat().st_size / 1e6
    print(f"[merge] wrote {path} ({size_mb:.0f} MB, weights and hyperparameters only)")


def write_merged_checkpoint(
    base: str | Path,
    finetuned: Sequence[str | Path],
    output: str | Path,
    method: str = "magmax",
    scaling_coef: float = 1.0,
    pretrained: Optional[str | Path] = None,
) -> Path:
    """Merge and write a checkpoint that inference can load."""
    state = merge_checkpoints(
        base, finetuned, method=method, scaling_coef=scaling_coef, pretrained=pretrained
    )
    save_state_dict(
        state,
        output,
        model_hparams(base),
        provenance={
            "base": str(base),
            "finetuned": [str(p) for p in finetuned],
            "method": method,
            "scaling_coef": scaling_coef,
            "pretrained": str(pretrained) if pretrained else None,
        },
    )
    return Path(output)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Merge fine-tuned checkpoints back toward a base checkpoint using "
            "MagMax or task-vector addition, to limit catastrophic forgetting."
        )
    )
    parser.add_argument("--base", required=True, help="Base checkpoint (e.g. the FTW model).")
    parser.add_argument(
        "--finetuned", required=True, nargs="+",
        help="One or more fine-tuned checkpoints to merge in.",
    )
    parser.add_argument("--output", required=True, help="Where to write the merged checkpoint.")
    parser.add_argument(
        "--method", choices=["magmax", "sum"], default="magmax",
        help="magmax keeps the largest-magnitude delta per weight (default).",
    )
    parser.add_argument(
        "--scaling-coef", type=float, default=1.0,
        help="Scale applied to the merged task vector (default: 1.0).",
    )
    parser.add_argument(
        "--pretrained", default=None,
        help="'imagenet' or a checkpoint path: the starting point task vectors "
             "are measured from. Default: the base checkpoint.",
    )
    args = parser.parse_args(argv)

    write_merged_checkpoint(
        args.base, args.finetuned, args.output, method=args.method,
        scaling_coef=args.scaling_coef, pretrained=args.pretrained,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
