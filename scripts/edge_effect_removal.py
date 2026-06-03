
import torch
import torch.nn.functional as F

@torch.no_grad()
def cosine_weight_2d_torch(h, w, device):
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    wy = 0.5 - 0.5*torch.cos(2*torch.pi * y / max(h-1, 1))
    wx = 0.5 - 0.5*torch.cos(2*torch.pi * x / max(w-1, 1))
    return torch.ger(wy, wx).clamp_min(1e-3)  # [h,w]

def make_tiles_coords(H, W, tile, stride):
    coords = []
    for top in range(0, H, stride):
        for left in range(0, W, stride):
            th = min(tile, H - top)
            tw = min(tile, W - left)
            coords.append((top, left, th, tw))
    return coords

@torch.no_grad()
def predict_stitch_logits(model, image, tile=1024, stride=896):
    """
    image: [1, C, H, W] on CUDA
    Returns: fused_mask [H,W] (long), fused_logits [H,W,Cout] (float)
    """
    assert image.ndim == 4 and image.size(0) == 1
    device = image.device
    _, _, H, W = image.shape

    # probe C_out
    top0, left0, th0, tw0 = 0, 0, min(tile,H), min(tile,W)
    probe = image[:, :, top0:top0+th0, left0:left0+tw0]
    out0 = model(probe)
    if isinstance(out0, (list, tuple)):
        out0 = out0[0]
    C_out = out0.shape[1]

    acc  = torch.zeros((H, W, C_out), device=device, dtype=torch.float32)
    wsum = torch.zeros((H, W, 1),       device=device, dtype=torch.float32)

    coords = make_tiles_coords(H, W, tile, stride)

    for (top, left, th, tw) in coords:
        patch = image[:, :, top:top+th, left:left+tw]  # no padding
        logits = model(patch)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]                        # [1,C_out,?,?]
        # If model changes size, resize back to the patch size (rare, but safe)
        if logits.shape[-2:] != (th, tw):
            logits = F.interpolate(logits, size=(th, tw), mode="bilinear", align_corners=False)

        logits_hwC = logits[0].permute(1,2,0)        # [th, tw, C_out]
        w = cosine_weight_2d_torch(th, tw, device).unsqueeze(-1)  # [th,tw,1]

        acc[top:top+th, left:left+tw, :]  += logits_hwC * w
        wsum[top:top+th, left:left+tw, :] += w

    fused_logits = acc / torch.clamp(wsum, min=1e-6)  # [H,W,C_out]
    fused_mask   = fused_logits.argmax(dim=-1).to(torch.int64)
    return fused_mask, fused_logits
