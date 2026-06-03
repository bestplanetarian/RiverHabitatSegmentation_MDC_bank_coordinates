import torch
import torch.nn.functional as F
import numpy as np
from collections import Counter



def split_image_overlapped(image_tensor, patch_size=1024, overlap=512):
    # image_tensor: [1,C,H,W] or [C,H,W]
    if image_tensor.dim() == 4 and image_tensor.size(0) == 1:
        image_tensor = image_tensor.squeeze(0)

    if image_tensor.dim() != 3:
        raise ValueError("Expected [C,H,W] after squeeze.")

    C, H, W = image_tensor.shape

    stride = patch_size - overlap
    assert stride > 0, "Stride must be >0."

    patches = []
    coords  = []

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            patch = image_tensor[:, y:y+patch_size, x:x+patch_size]

            # Pad if needed
            pad_bottom = max(0, patch_size - patch.shape[1])
            pad_right  = max(0, patch_size - patch.shape[2])
            if pad_bottom > 0 or pad_right > 0:
                patch = F.pad(patch, (0, pad_right, 0, pad_bottom), value=0)

            patches.append(patch)
            coords.append((y, x))

    return patches, coords, H, W





def reconstruct_image_majority(pred_patches, coords, H, W, patch_size, num_classes):
    # vote_counts: [num_classes, H, W]
    vote_counts = np.zeros((num_classes, H, W), dtype=np.uint32)

    for pred, (y, x) in zip(pred_patches, coords):
        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy()

        h_eff = min(patch_size, H - y)
        w_eff = min(patch_size, W - x)

        sub_pred = pred[:h_eff, :w_eff]  # shape: (h_eff, w_eff)

        # Accumulate votes (vectorized)
        for c in range(num_classes):
            vote_counts[c, y:y+h_eff, x:x+w_eff] += (sub_pred == c)

    # Majority voting
    final_pred = np.argmax(vote_counts, axis=0).astype(np.uint8)
    return final_pred





