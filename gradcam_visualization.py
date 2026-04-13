import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
import timm
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

# --- Configuration ---
DATA_DIR = "dataset_final"
MODEL_PATH = "best_model.pth"
MODEL_NAME = "convnext_tiny"
NUM_CLASSES = 2
IMAGE_SIZE = 224
DROPOUT_RATE = 0.3
OUTPUT_DIR = "evaluation_results/gradcam"
NUM_SAMPLES = 8  # Number of images to visualize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- Grad-CAM Implementation ---
class GradCAM:
    """Grad-CAM: Visual Explanations from Deep Networks."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap for the given input."""
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for target class
        target = output[0, target_class]
        target.backward()

        # Get gradients and activations
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # [C]

        # Weighted combination of activations
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32).to(device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU and normalize
        cam = torch.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy(), target_class, output


def overlay_heatmap(image, heatmap, alpha=0.4):
    """Overlay heatmap on original image."""
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = np.float32(heatmap_colored) * alpha + np.float32(image) * (1 - alpha)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def denormalize(tensor):
    """Reverse ImageNet normalization for visualization."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


# --- Load Model ---
print(f"Loading model from {MODEL_PATH}...")
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
model.head.drop = nn.Dropout(DROPOUT_RATE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()
print("Model loaded.")

# --- Identify Target Layer ---
# For ConvNeXt, the last convolutional stage is model.stages[-1]
target_layer = model.stages[-1]
grad_cam = GradCAM(model, target_layer)

# --- Load Test Images ---
test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform)
class_names = test_dataset.classes

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Select sample images (balanced across classes if possible)
indices = list(range(min(NUM_SAMPLES, len(test_dataset))))

print(f"\nGenerating Grad-CAM for {len(indices)} images...")

fig, axes = plt.subplots(len(indices), 3, figsize=(12, 4 * len(indices)))
if len(indices) == 1:
    axes = [axes]

for i, idx in enumerate(indices):
    input_tensor, true_label = test_dataset[idx]
    input_batch = input_tensor.unsqueeze(0).to(device)
    
    # Mask background before Grad-CAM (since > 0 will zero out deep negative background areas)
    input_batch = input_batch * (input_batch > 0)

    # Generate Grad-CAM
    heatmap, pred_class, output = grad_cam.generate(input_batch)
    probs = torch.softmax(output, dim=1)[0]

    # Original image
    orig_img = denormalize(input_tensor)

    # Overlay
    overlay = overlay_heatmap(orig_img, heatmap)

    # Plot
    axes[i][0].imshow(orig_img)
    axes[i][0].set_title(f"Original\nTrue: {class_names[true_label]}", fontsize=10)
    axes[i][0].axis('off')

    axes[i][1].imshow(heatmap, cmap='jet')
    axes[i][1].set_title("Grad-CAM Heatmap", fontsize=10)
    axes[i][1].axis('off')

    axes[i][2].imshow(overlay)
    pred_label = class_names[pred_class]
    conf = probs[pred_class].item() * 100
    axes[i][2].set_title(f"Overlay\nPred: {pred_label} ({conf:.1f}%)", fontsize=10)
    axes[i][2].axis('off')

    # Save individual overlay too
    individual_path = os.path.join(OUTPUT_DIR, f"gradcam_{idx}_{class_names[true_label]}.png")
    Image.fromarray(overlay).save(individual_path)

plt.suptitle("Grad-CAM Visualization — Where the Model is Looking", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
grid_path = os.path.join(OUTPUT_DIR, "gradcam_grid.png")
plt.savefig(grid_path, dpi=150, bbox_inches='tight')
plt.close()

print(f"\nGrad-CAM grid saved to {grid_path}")
print(f"Individual overlays saved to {OUTPUT_DIR}/")
print("Grad-CAM visualization complete!")
