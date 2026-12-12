import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

def generate_gradcam(predictor, image):
    model = predictor.model
    device = predictor.device

    model.eval()

    if isinstance(image, (str, bytes)):
        image = Image.open(image)

    image = image.convert("RGB")

    display_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224)
    ])

    display_image = display_transform(image)
    input_tensor = predictor.transform(image).unsqueeze(0).to(device)

    activations = []
    gradients = []

    target_layer = model.layer4[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()

        with torch.enable_grad():
            output = model(input_tensor)

            probabilities = F.softmax(output, dim=1)
            confidence, predicted_idx = probabilities.max(dim=1)

            score = output[0, predicted_idx.item()]
            score.backward()

        activation = activations[0]
        gradient = gradients[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activation).sum(dim=1)
        cam = F.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()
        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        cam = np.uint8(255 * cam)

        heatmap = Image.fromarray(cam).resize(
            display_image.size,
            Image.Resampling.BILINEAR
        )

        return {
            "predicted_idx": predicted_idx.item(),
            "confidence": float(confidence.item()),
            "heatmap": heatmap,
            "input_image": display_image
        }

    finally:
        forward_handle.remove()
        backward_handle.remove()