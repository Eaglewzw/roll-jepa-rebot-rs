"""Native-resolution antialiasing for recolored block boundaries."""
import cv2
import numpy as np


def _refine(src, dst):
    # Infer support from the actual correction, before the temporal pass.
    changed = ~cv2.inRange(cv2.absdiff(src, dst), (0, 0, 0), (3, 3, 3))
    left, top, width, height = cv2.boundingRect(changed)
    if not width:
        return
    # Leave a full kernel radius around the candidate support.
    roi = np.s_[max(0, top-4):top+height+4, max(0, left-4):left+width+4]
    src, dst = src[roi], dst[roi]
    support = changed[roi] // 255
    core = cv2.erode(support, None, iterations=2)
    y, x = np.nonzero(support - core)
    if not len(x):
        return

    # Estimate local block and background colors independently. Avoid using
    # the disputed outer two pixels to estimate the color of the face.
    def mean(samples, weights):
        return cv2.GaussianBlur(samples * weights[..., None], (9, 9), 1.8)[y, x]

    fg = core.astype(np.float32)
    bg = 1.0 - support.astype(np.float32)
    a = cv2.GaussianBlur(fg, (9, 9), 1.8)[y, x, None]
    b = cv2.GaussianBlur(bg, (9, 9), 1.8)[y, x, None]
    block = mean(src, fg) / np.maximum(a, 1e-6)
    target = mean(dst, fg) / np.maximum(a, 1e-6)
    table = mean(src, bg) / np.maximum(b, 1e-6)

    # Recover subpixel coverage by projecting the camera color onto the
    # background-to-object line. A shadow or a fingertip touching a face can
    # make this ill-conditioned, so fall back to a local coverage prior.
    observed = src[y, x].astype(np.float32)
    line = block - table
    contrast = (line * line).sum(1, keepdims=True)
    coverage = np.clip(((observed-table)*line).sum(1, keepdims=True)
                       / np.maximum(contrast, 1), 0, 1)
    residual = observed - table - line * coverage
    error = (residual*residual).sum(1, keepdims=True)
    confidence = contrast / (contrast + 740 + error * 3)
    confidence *= np.clip(a * 30, 0, 1) * np.clip(b * 30, 0, 1)
    smooth = cv2.GaussianBlur(dst, (5, 5), 0.94)[y, x].astype(np.float32)
    estimate = table + (target - table) * coverage
    dst[y, x] = np.rint(smooth + confidence * (estimate - smooth)).clip(0, 255)


def refine_boundaries(original, painted):
    """Refine recolored RGB in place, in the unpadded region only."""
    for src, dst in zip(original, painted, strict=True):
        _refine(src, dst)
    return painted


def refine_shadows(original, painted):
    """Suppress speckles after temporal filtering, without expanding support.

    The wood and a shaded yellow side overlap in hue. Their green-blue
    separation relative to the red-green separation distinguishes them.
    Keep strong blue, red and green paint outside this warm-shadow rule.
    """
    for src, dst in zip(original, painted, strict=True):
        changed = ~cv2.inRange(cv2.absdiff(src, dst), (0, 0, 0), (3, 3, 3))
        x, y, w, h = cv2.boundingRect(changed)
        if not w:
            continue
        roi = np.s_[max(0, y-3):y+h+3, max(0, x-3):x+w+3]
        src, dst = src[roi], dst[roi]
        active = changed[roi] != 0
        r, g, b = cv2.split(src.astype(np.float32))
        tone = g - b - 0.55 * (r - g)
        warm = np.clip((r-g+3)/12, 0, 1) * np.clip((177-r)/45, 0, 1)
        warm *= np.clip((g-b)/10, 0, 1) * np.clip((51-r+g)/18, 0, 1)
        coverage = np.clip((cv2.GaussianBlur(tone, (5, 5), 0.83)-9)/24, 0, 1)
        coverage = coverage * coverage * (3 - 2*coverage)
        delta = dst.astype(np.float32) - src
        delta *= (1 - warm * (1-coverage))[..., None]

        # Smooth only the correction in low-contrast shadow. In particular,
        # preserve the camera luminance gradient and edges of the fingers.
        low = cv2.GaussianBlur(delta, (5, 5), 1.03)
        texture = cv2.absdiff(src, cv2.GaussianBlur(src, (5, 5), 1))
        confidence = np.clip(1 - texture.max(2).astype(np.float32)/15, 0, 1)
        weight = warm * confidence * np.clip((52-b+g)/85, 0, 1)
        mix = delta + (low-delta)*weight[..., None]
        dst[active] = np.clip(np.rint(src[active]+mix[active]), 0, 255)

        # Remove isolated channel spikes introduced in nearly uniform areas.
        # Do not propagate into background pixels or across the silhouette.
        median = cv2.medianBlur(dst, 3)
        flat = cv2.inRange(texture, (0, 0, 0), (4, 4, 4))
        spike = ~cv2.inRange(cv2.absdiff(dst, median), (0, 0, 0), (6, 6, 6))
        adjust = (flat & spike & cv2.erode(changed[roi], None)) != 0
        dst[adjust] = median[adjust]
