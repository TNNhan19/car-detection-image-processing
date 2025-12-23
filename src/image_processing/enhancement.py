import cv2
import numpy as np

_LUT_CACHE = {}
_CLAHE_CACHE = {}

def _get_gamma_lut(gamma):
    if gamma not in _LUT_CACHE:
        inv = 1.0 / gamma
        _LUT_CACHE[gamma] = np.array(
            [(i / 255.0) ** inv * 255 for i in range(256)],
            dtype=np.uint8
        )
    return _LUT_CACHE[gamma]

def _get_clahe(clip):
    if clip not in _CLAHE_CACHE:
        _CLAHE_CACHE[clip] = cv2.createCLAHE(
            clipLimit=clip,
            tileGridSize=(8, 8)
        )
    return _CLAHE_CACHE[clip]

def enhance_preview(img, gamma, glare, sharpen):
    lut = _get_gamma_lut(gamma)
    img = cv2.LUT(img, lut)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = _get_clahe(glare)
    l = clahe.apply(l)

    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        img = cv2.addWeighted(img, 1 + sharpen, blur, -sharpen, 0)

    return img

def enhance_full(img, gamma, glare, sharpen, use_heavy_denoise=False):
    lut = _get_gamma_lut(gamma)
    img = cv2.LUT(img, lut)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = _get_clahe(glare)
    l = clahe.apply(l)

    img = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    if use_heavy_denoise:
        img = cv2.fastNlMeansDenoisingColored(
            img,
            None,
            h=10,
            hColor=10,
            templateWindowSize=7,
            searchWindowSize=21
        )
    else:
        img = cv2.bilateralFilter(img, 7, 50, 50)

    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        img = cv2.addWeighted(img, 1 + sharpen, blur, -sharpen, 0)

    return img

def enhance_frame(img):
    return enhance_full(
        img,
        gamma=1.5,
        glare=2.0,
        sharpen=0.5,
        use_heavy_denoise=False
    )
