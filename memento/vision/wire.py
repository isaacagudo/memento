"""How pictures and embeddings travel between memento and ``memento worker`` (photo analysis, ADR 0012).

Pictures go as one zip (stored, not compressed: thumbnails are already WebP or JPEG), named by their position.
Embeddings come back as JSON: the float32 matrix in base64, with its shape.
"""

import base64
import io
import zipfile

import numpy as np

MAX_PICTURES = 512


def pack_pictures(blobs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for i, data in enumerate(blobs):
            z.writestr("%05d" % i, data)
    return buf.getvalue()


def unpack_pictures(data):
    """The pictures of a body made by pack_pictures(), in order. ValueError if it is not one."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = sorted(z.namelist())
            if len(names) > MAX_PICTURES:
                raise ValueError("at most %d pictures per request" % MAX_PICTURES)
            if names != ["%05d" % i for i in range(len(names))]:
                raise ValueError("unexpected names in the zip")
            return [z.read(n) for n in names]
    except zipfile.BadZipFile as err:
        raise ValueError("not a zip of pictures: %s" % err)


def pack_vectors(vecs, **extra):
    vecs = np.ascontiguousarray(vecs, np.float32)
    return dict(extra, shape=list(vecs.shape), vectors=base64.b64encode(vecs.tobytes()).decode())


def unpack_vectors(out):
    shape = tuple(int(x) for x in out["shape"])
    return np.frombuffer(base64.b64decode(out["vectors"]), np.float32).reshape(shape).copy()
