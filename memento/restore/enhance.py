"""Enhancement modules: each improvement of a photo is a module, and a restoration run is an ordered list of steps
(ADR 0025).

A module says what it is (id, label, version), where it goes in the chain (its stage), which parameters it takes and
which models it needs, checks a step's parameters and the picture size, and applies the step to a picture. memento
turns the user's choices into steps, keeps them with the run (res_jobs.steps) and sends them to the runner, which
runs them in chain order:

    rotate (memento, ADR 0014) -> fix (original size: motion deblur, later colour, sky, ...) -> enlarge -> faces

The three modules here are the chain memento had before (ADR 0013, 0016, 0018), unchanged; a new improvement is a
new module added to MODULES. This file imports no numpy or ONNX Runtime: memento serve reads it without the
``[restore]`` extra; only apply() runs where the models are.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

STAGES = ("fix", "enlarge", "faces")    # chain order; inside a stage, modules run by their 'order'
SCALES = (1, 2, 4)
MAX_DEBLUR_PASSES = 3        # a second pass can sharpen more; a third rarely helps (ADR 0018)
MAX_SR_MEGAPIXELS = 2.5      # input size for super-resolution: x4 of 2.5 MP is 40 MP, about 0.5 GB while blending
MAX_DEBLUR_MEGAPIXELS = 16.0 # motion deblur at the original size: about 1 min on a Mac with CoreML (ADR 0018)


class OptionsError(ValueError):
    """The requested steps, models or sizes are not valid."""


@dataclass(frozen=True)
class Param:
    """One parameter of a module, described for the Restore panel and checked by Module.normalize."""
    name: str
    kind: str                   # "model" (an id of restore/models.py of kind model_kind), "int", "bool"
    default: object
    label: str
    model_kind: str = ""
    min: int | None = None
    max: int | None = None
    choices: tuple = ()         # "int": the values allowed, when not a range

    def describe(self):
        out = {"name": self.name, "kind": self.kind, "default": self.default, "label": self.label}
        if self.model_kind:
            out["model_kind"] = self.model_kind
        if self.min is not None:
            out["min"], out["max"] = self.min, self.max
        if self.choices:
            out["choices"] = list(self.choices)
        return out


@dataclass(frozen=True)
class Step:
    """A module with its parameters. 'params' is a sorted tuple of (name, value) so that a step is hashable and
    Options stays frozen; use Step.of() and step.get()."""
    id: str
    params: tuple = ()

    @classmethod
    def of(cls, id, **params):
        return cls(id, tuple(sorted(params.items())))

    def get(self, name, default=None):
        return dict(self.params).get(name, default)

    def as_dict(self):
        mod = MODULES.get(self.id)
        return {"id": self.id, "v": mod.version if mod else None, "params": dict(self.params)}


@dataclass
class Run:
    """What the steps of one run share on the runner: the Restorer (models, sessions, caches), progress, the
    execution provider, the live settings (restore/tuning.py), the references, how much the picture was enlarged so
    far, the picture before enlarging (the reference model reads faces there, ADR 0016) and the counts reported
    back."""
    restorer: object
    progress: object
    provider: str | None = None
    tune: dict = field(default_factory=dict)
    guard_with: str = "default"
    references: object = None
    scale: int = 1
    source: object = None
    counts: dict = field(default_factory=dict)


class Module:
    id = ""
    label = ""
    version = 1                 # raised when the same parameters give a different picture
    stage = "fix"
    order = 0                   # inside the stage
    params: tuple = ()
    note = ""

    def normalize(self, step: Step) -> Step:
        """The step with every parameter present and of the right type; raises OptionsError."""
        known = {p.name: p for p in self.params}
        extra = set(dict(step.params)) - set(known)
        if extra:
            raise OptionsError("%s takes no %s" % (self.label, ", ".join(sorted(extra))))
        out = {}
        for p in self.params:
            v = step.get(p.name, p.default)
            if p.kind == "bool":
                v = v in (True, 1, "1", "true", "yes")
            elif p.kind == "int":
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    raise OptionsError("%s: %s must be a number" % (self.label, p.name))
            elif p.kind == "model":
                v = v or None
            out[p.name] = v
        step = Step.of(self.id, **out)
        self.check(step)
        return step

    def check(self, step: Step):
        """Rules on the parameters beyond their types (models of the right kind, ranges)."""

    def check_size(self, width, height, step: Step):
        """Raises OptionsError when the picture is too large for this step."""

    def models(self, step: Step):
        """Model ids (restore/models.py) the step needs."""
        return []

    def describe_step(self, step: Step):
        """Short text for logs and the queue."""
        return self.id

    def suggest(self, measures: dict):
        """Whether the Restore panel should tick this module for a photo, from what memento measured (ADR 0022);
        None: no opinion."""
        return None

    def apply(self, run: Run, rgb, step: Step):
        """The step on a picture (uint8 RGB array); returns the new picture."""
        raise NotImplementedError

    def describe(self):
        return {"id": self.id, "label": self.label, "version": self.version, "stage": self.stage,
                "params": [p.describe() for p in self.params], "note": self.note}


def _model(model_id, kind, what):
    from .models import MODELS

    info = MODELS.get(model_id)
    if info is None or info.kind != kind:
        raise OptionsError("unknown %s model %r" % (what, model_id))
    return info


class Deblur(Module):
    """Motion deblur at the original size, run 'passes' times (ADR 0018)."""
    id, label, stage, order = "deblur", "Correct motion blur", "fix", 10
    params = (Param("model", "model", "nafnet-reds", "Model", model_kind="deblur"),
              Param("passes", "int", 1, "Passes", min=1, max=MAX_DEBLUR_PASSES))
    note = "removes the smear of a shaken camera, before enlarging"

    def check(self, step):
        _model(step.get("model"), "deblur", "motion-deblur")
        if not 1 <= step.get("passes") <= MAX_DEBLUR_PASSES:
            raise OptionsError("motion deblur runs 1 to %d times" % MAX_DEBLUR_PASSES)

    def check_size(self, width, height, step):
        mp = width * height / 1e6
        if mp > MAX_DEBLUR_MEGAPIXELS:
            raise OptionsError("%.1f MP is too large for motion deblur (up to %.0f MP)" % (mp, MAX_DEBLUR_MEGAPIXELS))

    def models(self, step):
        return [step.get("model")]

    def describe_step(self, step):
        passes = step.get("passes", 1)
        return "%s%s" % (step.get("model"), " x%d passes" % passes if passes > 1 else "")

    def suggest(self, measures):
        if "flagged" not in measures:
            return None
        return bool(measures["flagged"] and measures.get("why") == ["blurred"])

    def apply(self, run, rgb, step):
        return run.restorer.deblur(rgb, step.get("model"), run.progress, step.get("passes"), run.provider,
                                   run.tune.get("deblur_overlap", 64), run.guard_with)


class Enlarge(Module):
    """Super-resolution tile by tile, then a resize to the exact final scale (ADR 0013)."""
    id, label, stage = "enlarge", "Enlarge", "enlarge"
    params = (Param("model", "model", "general-x4v3", "Model", model_kind="sr"),
              Param("scale", "int", 2, "Final size", choices=SCALES))
    note = "more pixels from a super-resolution model"

    def check(self, step):
        info = _model(step.get("model"), "sr", "super-resolution")
        if step.get("scale") not in SCALES:
            raise OptionsError("scale must be one of %s" % ", ".join(map(str, SCALES)))
        if step.get("scale") > info.scale:
            raise OptionsError("%s enlarges up to x%d" % (info.label, info.scale))

    def check_size(self, width, height, step):
        mp = width * height / 1e6
        if mp > MAX_SR_MEGAPIXELS:
            raise OptionsError("%.1f MP is too large to enlarge (up to %.1f MP); it does not need it either"
                               % (mp, MAX_SR_MEGAPIXELS))

    def models(self, step):
        return [step.get("model")]

    def describe_step(self, step):
        return "%s x%d" % (step.get("model"), step.get("scale"))

    def apply(self, run, rgb, step):
        import numpy as np
        from PIL import Image

        from .engine import Upscaler

        h, w = rgb.shape[:2]
        scale = step.get("scale")
        run.progress.set("loading model")
        sess = run.restorer._session(step.get("model"), run.provider, run.progress)
        run.progress.check()
        rgb = Upscaler(sess, run.tune.get("sr_overlap", 32), guard_with=run.guard_with)(rgb, run.progress)
        if rgb.shape[1] != w * scale:
            rgb = np.asarray(Image.fromarray(rgb).resize((w * scale, h * scale), Image.LANCZOS))
        run.scale *= scale
        return rgb


class Faces(Module):
    """Face restoration after enlarging: CodeFormer, or DMDNet with the references the user chose (ADR 0016)."""
    id, label, stage = "faces", "Restore faces", "faces"
    params = (Param("references", "bool", False, "With the references you chose"),)
    note = "rebuilds the faces; with references, from good pictures of the same person"

    def models(self, step):
        from .models import DETECTOR, FACE_MODEL, REF_DICT, REF_MODEL

        return [FACE_MODEL, DETECTOR] + ([REF_MODEL, REF_DICT] if step.get("references") else [])

    def describe_step(self, step):
        return "faces with references" if step.get("references") else "faces"

    def apply(self, run, rgb, step):
        from .engine import FaceRestorer
        from .models import DETECTOR, FACE_MODEL

        r, progress = run.restorer, run.progress
        targets, ref_model = (r.reference_targets(run.references, run.scale, progress, run.provider)
                              if step.get("references") else ((), None))
        progress.set("loading face model")
        fr = FaceRestorer(r._session(FACE_MODEL, run.provider, progress), r.models.path(DETECTOR),
                          min_face=run.tune.get("min_face", 24))
        progress.set("finding faces")
        rgb, n, n_refs = fr(rgb, enlarged=run.scale, progress=progress, targets=targets, reference_model=ref_model,
                            source=run.source)
        run.counts["faces"] = run.counts.get("faces", 0) + n
        run.counts["faces_with_references"] = run.counts.get("faces_with_references", 0) + n_refs
        return rgb


MODULES = {m.id: m for m in (Deblur(), Enlarge(), Faces())}
BUILT_IN = ("deblur", "enlarge", "faces")    # the modules Options also spells as fields (the older API and columns)


def module(step_id):
    mod = MODULES.get(step_id)
    if mod is None:
        raise OptionsError("unknown enhancement %r: update memento where the runs are made" % step_id)
    return mod


def chain_order(steps):
    """The steps sorted as they run: by stage, then by the module's order."""
    return sorted(steps, key=lambda s: (STAGES.index(module(s.id).stage), module(s.id).order))


def parse_steps(data):
    """Steps from JSON text or a list of {"id": ..., "params": {...}} (the API, the worker, res_jobs.steps)."""
    if isinstance(data, (str, bytes)):
        try:
            data = json.loads(data)
        except ValueError:
            raise OptionsError("steps are a JSON list")
    if not isinstance(data, list):
        raise OptionsError("steps are a list")
    out = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise OptionsError('each step is {"id": ..., "params": {...}}')
        params = item.get("params") or {}
        if not isinstance(params, dict):
            raise OptionsError("the parameters of %s are an object" % item["id"])
        out.append(Step.of(item["id"], **params))
    if len({s.id for s in out}) != len(out):
        raise OptionsError("a module appears twice")
    return out


def dump_steps(steps):
    return json.dumps([s.as_dict() for s in steps], sort_keys=True)


def describe():
    """Every module, in chain order, for the API (the Restore panel) and the worker's /health."""
    return [m.describe() for m in sorted(MODULES.values(), key=lambda m: (STAGES.index(m.stage), m.order))]
