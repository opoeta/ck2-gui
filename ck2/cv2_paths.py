"""OpenCV for Windows opens images with the system's old code page: a folder with an accent or any other letter
outside ASCII can't be read or written ("José", "日本"). These two read and write the bytes in Python instead.

Used by the app's own scripts (refine.py) and, through jobs.engine_hook, by the engine, whose files aren't changed."""
import os


def patch(cv2):
    if os.name != "nt" or hasattr(cv2.imread, "original"):
        return
    import numpy as np
    read, write = cv2.imread, cv2.imwrite

    def imread(path, *args, **kw):
        if str(path).isascii():
            return read(path, *args, **kw)
        try:
            data = np.fromfile(path, np.uint8)
        except OSError:
            return None  # as OpenCV answers
        return cv2.imdecode(data, *(args or [kw.get("flags", cv2.IMREAD_COLOR)])) if data.size else None

    def imwrite(path, img, *args, **kw):
        if str(path).isascii():
            return write(path, img, *args, **kw)
        ok, data = cv2.imencode(os.path.splitext(str(path))[1], img, *args, **kw)
        try:
            data.tofile(path)
        except OSError:
            return False
        return ok
    imread.original = read
    cv2.imread, cv2.imwrite = imread, imwrite
