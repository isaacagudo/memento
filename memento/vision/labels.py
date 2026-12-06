"""The zero-shot labels of photo analysis (ADR 0012, ADR 0019): groups of competing prompts, and the flags.

Classes in a group compete (softmax over the group); each class averages the text embeddings of its prompts. The
groups and prompts of the feasibility study are kept word for word, because the 0.80 threshold was judged on them.
``blur_kind`` is new: among blurry photos it tells camera shake (which motion deblur can fix) from a missed focus.
"""

import hashlib
import json

MODEL = "ViT-B-32__openai"   # the CLIP model whose embeddings memento.db keeps
LOGIT_SCALE = 100.0          # CLIP's learned temperature

GROUPS = {
    "sharpness": {
        "sharp": ["a sharp photo", "a crisp, in-focus photo", "a clear and detailed photo"],
        "blurry": ["a blurry photo", "an out-of-focus photo", "a photo with motion blur", "a shaky, blurred snapshot"],
    },
    "blur_kind": {
        "motion": ["a photo blurred by camera shake", "a photo with motion blur streaks",
                   "a long exposure photo blurred because the camera moved"],
        "focus": ["an out-of-focus photo", "a photo with the focus missed, soft everywhere",
                  "a photo where the background is in focus but the subject is blurred"],
    },
    "exposure": {
        "well_exposed": ["a well exposed photo", "a photo with good lighting"],
        "too_dark": ["an underexposed photo that is too dark", "a dark photo where little can be seen"],
        "too_bright": ["an overexposed, washed-out photo", "a photo that is too bright"],
    },
    "quality": {
        "good": ["a good photo", "a high quality photo", "a professional looking photo"],
        "bad": ["a bad photo", "a low quality photo", "a grainy, noisy photo",
                "a photo with heavy compression artifacts"],
    },
    "light": {
        "daylight_outdoors": ["a photo taken outdoors in daylight"],
        "night": ["a photo taken at night", "a night scene with city lights"],
        "fog": ["a foggy or misty landscape", "a photo taken in fog"],
        "sky_sunset": ["a photo of the sky", "a sunset or sunrise", "a photo of clouds"],
        "indoors_flash": ["an indoor photo taken with flash"],
        "indoors_dim": ["a dimly lit indoor photo"],
    },
    "subject": {
        "people_portrait": ["a portrait of a person", "a close-up photo of a face"],
        "people_group": ["a group of people", "a family photo", "people at a party"],
        "animal": ["a photo of a pet", "a photo of a dog", "a photo of a cat", "a photo of an animal"],
        "landscape": ["a landscape photo", "a photo of mountains", "a beach", "a photo of nature"],
        "city": ["a city street", "a photo of buildings", "a monument"],
        "indoor_room": ["a room inside a house", "a living room", "a kitchen"],
        "food": ["a photo of food", "a meal on a table"],
        "document": ["a scanned document", "a screenshot", "a photo of text"],
        "object": ["a close-up photo of an object", "a product photo"],
        "vehicle": ["a photo of a car", "a boat", "an airplane"],
    },
}

# Weak-photo flags: a photo is flagged when its class scores at least THRESHOLD in its group. The user's own mark
# ("yes" or "no") always wins over the score.
THRESHOLD = 0.80
FLAGS = {
    "blurry": "sharpness.blurry",
    "bad_quality": "quality.bad",
    "dim_indoors": "light.indoors_dim",
}
MOTION = "blur_kind.motion"   # shown with a blurry flag: camera shake (>= 0.5) or missed focus
MIN_STORED = 0.01             # lower scores are not stored (a missing score reads as 0)


def flag_sql(flag, alias="a"):
    """SQL condition: the asset 'alias' is flagged (score over the threshold, or marked yes; never if marked no)."""
    mark = "SELECT 1 FROM main.vis_marks m WHERE m.hash = %s.hash AND m.label = '%s' AND m.value = %%d" % (alias, flag)
    return ("(EXISTS (%s) OR (EXISTS (SELECT 1 FROM main.vis_scores s WHERE s.hash = %s.hash AND s.label = '%s' "
            "AND s.score >= %s) AND NOT EXISTS (%s)))" % (mark % 1, alias, FLAGS[flag], THRESHOLD, mark % 0))


def classes():
    """[(key 'group.class', [prompts])] in a stable order."""
    return [("%s.%s" % (g, c), prompts) for g, cs in GROUPS.items() for c, prompts in cs.items()]


def prompts():
    """Every distinct prompt, in a stable order."""
    return list(dict.fromkeys(p for _, ps in classes() for p in ps))


def version():
    """Changes whenever a prompt, a group or the scale changes: the scores are then computed again."""
    data = json.dumps({"groups": GROUPS, "scale": LOGIT_SCALE}, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def score(np, images, text):
    """{key: scores} for unit image embeddings (n, d) and {prompt: unit text embedding}."""
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    out = {}
    for g, cs in GROUPS.items():
        names = list(cs)
        vecs = unit(np.stack([np.mean([text[p] for p in cs[n]], axis=0) for n in names]))
        logits = LOGIT_SCALE * images @ vecs.T
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        for i, n in enumerate(names):
            out["%s.%s" % (g, n)] = p[:, i]
    return out
