"""Build the Detectron2 config and trainer for one (model, seed) run.

Everything not overridden here comes from the official config file: optimizer,
base LR, weight decay (incl. norm/embedding rules), warmup, gradient clipping,
backbone LR multiplier, losses, pixel mean/std, input format and inference
post-processing (D7).

Overrides (and why):
- MODEL.WEIGHTS          -> local ImageNet backbone file (no COCO panoptic weights)
- datasets, class counts -> aquatic 11-class taxonomy
- SOLVER.IMS_PER_BATCH, MAX_ITER, STEPS -> common budget (D5); official schedule
                            shape kept as fractions of the budget
- AMP                    -> enabled for all (D8)
- Panoptic FPN           -> full-model gradient-norm clipping (models.yaml: divergence fix)
- SyncBN -> BN           -> single-GPU training (same statistics at batch 16)
- train augmentation     -> shared geometric policy (D4)
- test size              -> native 640x480
"""
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import yaml

from . import paths

_ENV_SOURCES = {"panoptic_core": "core", "mask2former": "mask2"}


def load_yaml(name):
    return yaml.safe_load((paths.CONFIGS / name).read_text())


def model_entry(model):
    models = load_yaml("models.yaml")["models"]
    if model not in models:
        raise SystemExit(f"Unknown model '{model}'. Choose from: {', '.join(models)}")
    return models[model]


def _import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _maskformer_fp32_matcher():
    """Numerical-safety fix for MaskFormer under mixed precision (AMP).

    MaskFormer's Hungarian matcher computes its focal and dice costs with
    matrix products over all mask pixels. Under AMP these run in float16 and
    overflow to Inf once masks become confident, which crashes training
    ("cost matrix is infeasible"; observed at iteration ~1,340 in a laptop
    overfit test). Mask2Former -- the authors' follow-up -- fixed this in its
    own matcher by disabling autocast and casting to float32 (matcher.py,
    lines 134-136). This applies the same fix to MaskFormer from outside its
    pinned source. It changes only the precision of the matching step; the
    architecture, losses and predictions are unchanged."""
    import torch
    from mask_former.modeling.matcher import HungarianMatcher

    if getattr(HungarianMatcher, "_aquatic_fp32", False):
        return
    original = HungarianMatcher.memory_efficient_forward

    def memory_efficient_forward(self, outputs, targets):
        with torch.cuda.amp.autocast(enabled=False):
            outputs = dict(outputs)
            for k in ("pred_logits", "pred_masks"):
                outputs[k] = outputs[k].float()
            return original(self, outputs, targets)

    HungarianMatcher.memory_efficient_forward = memory_efficient_forward
    HungarianMatcher._aquatic_fp32 = True


def _project(entry):
    """Return (cfg, official Trainer class, config root, mapper factory)."""
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultTrainer

    src = paths.SOURCES / _ENV_SOURCES[entry["environment"]]
    cfg = get_cfg()
    project = entry["project"]

    if project == "detectron2":
        from detectron2.data import DatasetMapper

        from detectron2.data.transforms import PadTransform, TransformList

        class CropSafeMapper(DatasetMapper):
            """recompute_boxes makes boxes follow the cropped instance masks;
            skip it for images without thing instances (no masks to use).

            Padding fix (2026-12-01): FixedSizeCrop pads segmentations with
            seg_pad_value=255 (= ignore for sem_seg). Instance masks (RLE) go through
            the same apply_segmentation, so the padding border became 255 -> True in
            EVERY instance mask (and in the recomputed boxes). Instance annotations now
            use the same transforms with segmentation padding 0 (background); the
            semantic target keeps 255 (ignore). Image and geometry are unchanged."""

            @staticmethod
            def _zero_pad(transforms):
                return TransformList([
                    PadTransform(t.x0, t.y0, t.x1, t.y1, t.orig_w, t.orig_h, t.pad_value, seg_pad_value=0)
                    if isinstance(t, PadTransform) else t for t in transforms.transforms])

            def _transform_annotations(self, dataset_dict, transforms, image_shape):
                has = any(o.get("iscrowd", 0) == 0 for o in dataset_dict.get("annotations", []))
                keep, self.recompute_boxes = self.recompute_boxes, self.recompute_boxes and has
                try:
                    super()._transform_annotations(dataset_dict, self._zero_pad(transforms), image_shape)
                finally:
                    self.recompute_boxes = keep

        def mapper(cfg, augs):
            return CropSafeMapper(cfg, True, augmentations=augs, recompute_boxes=True)
        return cfg, DefaultTrainer, src / "detectron2", mapper

    if project == "panoptic_deeplab":
        root = src / "detectron2" / "projects" / "Panoptic-DeepLab"
        sys.path.insert(0, str(root))
        from detectron2.projects.deeplab import add_deeplab_config
        from detectron2.projects.panoptic_deeplab import (
            PanopticDeeplabDatasetMapper, add_panoptic_deeplab_config)
        add_deeplab_config(cfg)
        add_panoptic_deeplab_config(cfg)
        trainer = _import_file(root / "train_net.py", "pdl_train_net").Trainer

        def mapper(cfg, augs):
            return PanopticDeeplabDatasetMapper(cfg, augmentations=augs)
        return cfg, trainer, root, mapper

    if project == "maskformer":
        root = src / "MaskFormer"
        sys.path.insert(0, str(root))
        from detectron2.projects.deeplab import add_deeplab_config
        from mask_former import add_mask_former_config
        from mask_former.data.dataset_mappers.mask_former_panoptic_dataset_mapper import (
            MaskFormerPanopticDatasetMapper)
        add_deeplab_config(cfg)
        add_mask_former_config(cfg)
        _maskformer_fp32_matcher()
        trainer = _import_file(root / "train_net.py", "maskformer_train_net").Trainer

        def mapper(cfg, augs):
            return MaskFormerPanopticDatasetMapper(cfg, True, augmentations=augs)
        return cfg, trainer, root, mapper

    if project == "mask2former":
        root = src / "Mask2Former"
        sys.path.insert(0, str(root))
        from detectron2.projects.deeplab import add_deeplab_config
        from mask2former import add_maskformer2_config
        from mask2former.data.dataset_mappers.mask_former_panoptic_dataset_mapper import (
            MaskFormerPanopticDatasetMapper)
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)
        trainer = _import_file(root / "train_net.py", "mask2former_train_net").Trainer

        def mapper(cfg, augs):
            return MaskFormerPanopticDatasetMapper(cfg, True, augmentations=augs)
        return cfg, trainer, root, mapper

    raise ValueError(project)


def iterations_per_epoch(batch_size):
    return math.ceil(load_yaml("study.yaml")["data"]["train_images"] / batch_size)


def build(model, seed, output_dir, batch_size=None, epochs=None, max_iter=None,
          eval_period=None, checkpoint_period=None, num_workers=4,
          train_set="aquatic_train", val_set="aquatic_val", device="cuda", no_eval=False):
    """Return (frozen cfg, trainer class, entry, study settings)."""
    from detectron2.config import CfgNode

    study = load_yaml("study.yaml")
    entry = model_entry(model)
    cfg, base_trainer, root, mapper_factory = _project(entry)
    cfg.set_new_allowed(True)
    cfg.merge_from_file(str(root / entry["config"]))
    cfg.set_new_allowed(False)

    tr = study["training"]
    batch = batch_size or tr["batch_size"]
    ipe = iterations_per_epoch(batch)
    if max_iter is None:
        max_iter = ipe * (epochs or tr["epochs"])

    suffix = "" if entry["dataset_style"] == "separated" else "_panoptic"

    def dataset_name(name):   # "aquatic_<split>[_subset]" -> style-specific registration
        if name.endswith("_subset"):
            return name[: -len("_subset")] + suffix + "_subset"
        return name + suffix
    cfg.DATASETS.TRAIN = (dataset_name(train_set),)
    cfg.DATASETS.TEST = (dataset_name(val_set),)

    weights = paths.PRETRAINED / entry["imagenet_weights"]
    if not weights.exists():
        raise SystemExit(f"Missing ImageNet weights: {weights}")
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.DEVICE = device
    cfg.SEED = int(seed)
    cfg.OUTPUT_DIR = str(output_dir)
    cfg.DATALOADER.NUM_WORKERS = num_workers

    cfg.SOLVER.IMS_PER_BATCH = batch
    cfg.SOLVER.MAX_ITER = int(max_iter)
    cfg.SOLVER.STEPS = tuple(int(round(f * max_iter)) for f in entry["lr_step_fractions"])
    cfg.SOLVER.AMP.ENABLED = bool(tr["amp"])
    cfg.SOLVER.CHECKPOINT_PERIOD = int(checkpoint_period or ipe * tr["checkpoint_every_epochs"])
    cfg.TEST.EVAL_PERIOD = int(eval_period or ipe * tr["validation_every_epochs"])

    te = study["test"]
    cfg.INPUT.MIN_SIZE_TEST = te["min_size"]
    cfg.INPUT.MAX_SIZE_TEST = te["max_size"]
    cfg.INPUT.MIN_SIZE_TRAIN = (study["data"]["image_height"],)   # unused: shared mapper
    cfg.INPUT.MAX_SIZE_TRAIN = study["data"]["image_width"]

    n_classes = len(json.loads((paths.DATASET / "classes.json").read_text())["categories"])
    if entry["project"] == "detectron2":
        cfg.INPUT.MASK_FORMAT = "bitmask"
        n_thing = sum(c["isthing"] for c in json.loads((paths.DATASET / "classes.json").read_text())["categories"])
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = n_thing
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = n_classes - n_thing + 1   # stuff + "things"
    else:
        cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = n_classes
    if entry["project"] == "panoptic_deeplab":
        cfg.MODEL.RESNETS.NORM = "BN"
        cfg.MODEL.SEM_SEG_HEAD.NORM = "BN"
        cfg.MODEL.INS_EMBED_HEAD.NORM = "BN"
        cfg.MODEL.PANOPTIC_DEEPLAB.SIZE_DIVISIBILITY = 32
        # ASPP image-pooling kernel = training crop / output stride (official
        # convention). Our crop (and test size) is 480x640 -> 30x40 features.
        aug = study["augmentation"]
        cfg.INPUT.CROP.ENABLED = True
        cfg.INPUT.CROP.TYPE = "absolute"
        cfg.INPUT.CROP.SIZE = (aug["crop_height"], aug["crop_width"])
    if entry["project"] in ("maskformer", "mask2former"):
        t = cfg.MODEL.MASK_FORMER.TEST
        t.PANOPTIC_ON = True
        if "SEMANTIC_ON" in t:
            t.SEMANTIC_ON = False
        if "INSTANCE_ON" in t:
            t.INSTANCE_ON = False

    # record study-level settings inside the config dump for provenance
    cfg.set_new_allowed(True)
    cfg.AQUATIC = CfgNode(dict(
        MODEL_KEY=model, AUGMENTATION=CfgNode(study["augmentation"]),
        SELECTION_METRIC=tr["selection_metric"], CHECKPOINTS_TO_KEEP=tr["checkpoints_to_keep"],
        ITERATIONS_PER_EPOCH=ipe, NO_EVAL=bool(no_eval), LABELS=paths.LABELS,
        CLIP_FULL_MODEL_NORM=float(entry.get("clip_full_model_norm", 0.0))))
    cfg.freeze()
    trainer = make_trainer(base_trainer, mapper_factory)
    return cfg, trainer, entry, study


def make_trainer(base, mapper_factory):
    from detectron2.data import build_detection_train_loader
    from detectron2.engine import hooks
    from detectron2.evaluation import COCOPanopticEvaluator

    from .data import shared_augmentations
    from .hooks import PersistentBestCheckpointer

    class AquaticTrainer(base):
        @classmethod
        def build_optimizer(cls, cfg, model):
            opt = super().build_optimizer(cfg, model)
            max_norm = cfg.AQUATIC.CLIP_FULL_MODEL_NORM
            if max_norm <= 0:
                return opt
            # Clip the L2 norm of ALL gradients together before each step. Under AMP the
            # GradScaler unscales gradients before calling step(), so the cap is on true norms.
            import torch

            class FullModelClip(type(opt)):
                def step(self, closure=None):
                    params = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
                    torch.nn.utils.clip_grad_norm_(params, max_norm)
                    return super().step(closure=closure)
            opt.__class__ = FullModelClip
            return opt

        @classmethod
        def build_train_loader(cls, cfg):
            augs = shared_augmentations(dict(cfg.AQUATIC.AUGMENTATION))
            return build_detection_train_loader(cfg, mapper=mapper_factory(cfg, augs))

        @classmethod
        def build_evaluator(cls, cfg, dataset_name, output_folder=None):
            out = output_folder or os.path.join(cfg.OUTPUT_DIR, "validation")
            return COCOPanopticEvaluator(dataset_name, out)

        def build_hooks(self):
            hs = super().build_hooks()
            for i, h in enumerate(hs):
                if isinstance(h, hooks.PeriodicCheckpointer):
                    hs[i] = hooks.PeriodicCheckpointer(
                        self.checkpointer, self.cfg.SOLVER.CHECKPOINT_PERIOD,
                        max_iter=self.cfg.SOLVER.MAX_ITER,
                        max_to_keep=self.cfg.AQUATIC.CHECKPOINTS_TO_KEEP)
            if self.cfg.AQUATIC.NO_EVAL:          # benchmarking only
                return [h for h in hs if not isinstance(h, hooks.EvalHook)]
            idx = next(i for i, h in enumerate(hs) if isinstance(h, hooks.EvalHook))
            hs.insert(idx + 1, PersistentBestCheckpointer(
                self.cfg.TEST.EVAL_PERIOD, self.checkpointer,
                self.cfg.AQUATIC.SELECTION_METRIC, mode="max", file_prefix="model_best",
                state_file=os.path.join(self.cfg.OUTPUT_DIR, "best_metric.json")))
            return hs

    return AquaticTrainer


def backbone_load_report(cfg, trainer_cls, entry):
    """Load the ImageNet weights into a fresh model and classify every key.

    Returns a dict; 'ok' is True only if every backbone parameter/buffer was
    loaded (except documented new layers) and nothing outside the backbone was
    loaded (i.e. no segmentation-head weights came from the file)."""
    import torch
    from detectron2.checkpoint import DetectionCheckpointer

    model = trainer_cls.build_model(cfg)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ck = DetectionCheckpointer(model)
    checkpoint = ck._load_file(cfg.MODEL.WEIGHTS)
    incompatible = ck._load_model(checkpoint)
    after = model.state_dict()

    prefix = entry["backbone_prefix"]
    allowed = [re.compile(p) for p in entry.get("allowed_missing_backbone", [])]
    missing = set(incompatible.missing_keys)
    keys = list(after)
    bb = [k for k in keys if k.startswith(prefix)]
    bb_missing = [k for k in bb if k in missing and not k.endswith("num_batches_tracked")]
    bb_missing_bad = [k for k in bb_missing if not any(p.search(k) for p in allowed)]
    loaded_outside = [k for k in keys if not k.startswith(prefix) and k not in missing
                      and not k.endswith("num_batches_tracked")]
    changed_outside = [k for k in loaded_outside
                       if not torch.equal(before[k].cpu(), after[k].cpu())]
    n = lambda ks: int(sum(after[k].numel() for k in ks))
    head = [k for k in keys if not k.startswith(prefix)]
    report = dict(
        weights=cfg.MODEL.WEIGHTS,
        backbone_prefix=prefix,
        backbone_tensors=len(bb), backbone_params=n(bb),
        backbone_loaded_tensors=len(bb) - len(bb_missing),
        backbone_new_tensors_allowed=sorted(set(bb_missing) - set(bb_missing_bad)),
        backbone_missing_unexpected=sorted(bb_missing_bad),
        non_backbone_tensors=len(head), non_backbone_params=n(head),
        non_backbone_loaded_from_file=sorted(changed_outside),
        unused_keys_in_file=sorted(incompatible.unexpected_keys)[:50],
        shape_mismatches=[list(x) for x in incompatible.incorrect_shapes],
    )
    report["ok"] = (not bb_missing_bad and not changed_outside
                    and not incompatible.incorrect_shapes)
    return report
