import cv2
import numpy as np
from PIL import Image
import io

def process_image(image_bytes: bytes) -> Image.Image:
    """
    Processes the raw image bytes using OpenCV to normalize brightness,
    correct color, and prepare it for the Transformer model.
    """
    # 1. Decode image bytes to OpenCV format (BGR)
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image provided")

    # 2. Convert to LAB color space for brightness equalization
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to the L-channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    # 4. Merge back and convert to BGR
    limg = cv2.merge((cl, a, b))
    img_corrected = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # 5. Simple White Balance (Grayworld assumption)
    result = cv2.cvtColor(img_corrected, cv2.COLOR_BGR2LAB)
    avg_a = np.average(result[:, :, 1])
    avg_b = np.average(result[:, :, 2])
    result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
    result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
    img_white_balanced = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

    # 6. Convert to RGB and then to PIL Image for the HuggingFace Transformer
    img_rgb = cv2.cvtColor(img_white_balanced, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    
    return pil_img
