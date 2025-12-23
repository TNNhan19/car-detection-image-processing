import cv2
import numpy as np

def detect_image_conditions(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    bright_ratio = np.sum(v > 230) / v.size

    conditions = []

    if mean_intensity < 90:
        conditions.append("LOW_LIGHT")
    if bright_ratio > 0.15:
        conditions.append("SUN_GLARE")
    if 0.02 < bright_ratio < 0.08:
        conditions.append("HEADLIGHT_GLARE")
    if lap_var < 80:
        conditions.append("BLUR")
    if np.std(gray) > 55:
        conditions.append("NOISE_RAIN")

    return conditions

def detect_image_conditions(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    bright_ratio = np.sum(v > 230) / v.size

    conditions = []
    if mean_intensity < 90:
        conditions.append("LOW_LIGHT")
    if bright_ratio > 0.15:
        conditions.append("SUN_GLARE")
    if 0.02 < bright_ratio < 0.08:
        conditions.append("HEADLIGHT_GLARE")
    if lap_var < 80:
        conditions.append("BLUR")
    if np.std(gray) > 55:
        conditions.append("NOISE_RAIN")
    return conditions