"""VAEFormer training objectives, arranged by paper Eqs. (12)–(23)."""

import torch
import torch.nn.functional as F


def _conditional_kl(means, logvars, prior_means, prior_logvars):
    """Eq. (15). Sum over latent dimensions and tissue branches, then average cases."""
    kl = 0
    for mu, logvar, prior_mu, prior_logvar in zip(means, logvars, prior_means, prior_logvars):
        logvar_difference = logvar - prior_logvar
        kl_per_dim = 0.5 * (
            torch.expm1(logvar_difference) - logvar_difference
            + (mu - prior_mu).square() * torch.exp(-prior_logvar)
        )
        kl = kl + kl_per_dim.sum(dim=1)
    return kl.mean()


def lrig_loss(reference, posterior, config, epoch, *, hu_min, hu_scale):
    """Eqs. (13)–(16). Tissue and full-volume reconstruction plus conditional KL."""
    _, (bone, soft), means, logvars, prior_means, prior_logvars = posterior
    threshold = (config.lrig_bone_threshold_hu - hu_min) / hu_scale
    temperature = max(config.lrig_tissue_temperature_hu / hu_scale, 1e-4)
    bone_mask = torch.sigmoid((reference - threshold) / temperature)
    tissue = 0.5 * (
        (bone - bone_mask * reference).square()
        + (soft - (1.0 - bone_mask) * reference).square()
    ).mean()
    full = _charbonnier(bone + soft, reference)
    kl = _conditional_kl(
        means, logvars, prior_means, prior_logvars,
    )
    kl_weight = config.kl_weight
    if config.kl_anneal_epochs > 0:
        kl_weight *= min(1.0, epoch / config.kl_anneal_epochs)
    return tissue + config.lrig_full_recon_weight * full + kl_weight * kl


def _window(volume, lo_hu, hi_hu, hu_min, hu_scale):
    lo = (lo_hu - hu_min) / hu_scale
    hi = (hi_hu - hu_min) / hu_scale
    return ((volume - lo) / (hi - lo)).clamp(0, 1)


def _charbonnier(pred, target, mask=None):
    error = torch.sqrt((pred - target).pow(2) + 1e-6)
    if mask is None:
        return error.mean()
    weights = mask.flatten(1).sum(dim=1)
    weight_sum = torch.where(weights > 0, weights, 1.0)
    return ((error * mask).flatten(1).sum(dim=1) / weight_sum).mean()


def _gradient_magnitude(volume):
    gradients = []
    for axis in range(3):
        kernel = volume.new_zeros((1, 1, 3, 3, 3))
        front = [1, 1, 1]
        back = [1, 1, 1]
        front[axis] = 0
        back[axis] = 2
        kernel[(0, 0, *front)] = -0.5
        kernel[(0, 0, *back)] = 0.5
        gradients.append(F.conv3d(volume, kernel, padding=1))
    return torch.linalg.vector_norm(torch.stack(gradients), dim=0)


def _reference_tissues(target, bone_threshold_hu, tissue_temperature_hu, hu_min, hu_scale):
    bone_threshold = (bone_threshold_hu - hu_min) / hu_scale
    temperature = max(tissue_temperature_hu / hu_scale, 1e-4)
    core = torch.sigmoid((target - bone_threshold) / temperature)
    support = F.max_pool3d(core, kernel_size=5, stride=1, padding=2)

    body_threshold = (-800.0 - hu_min) / hu_scale
    body = torch.sigmoid((target - body_threshold) / (120.0 / hu_scale))
    soft = ((1.0 - core) * body).clamp(0, 1)
    return core, support, soft


def _soft_dice_loss(pred, target, eps=1e-6):
    dims = tuple(range(1, pred.ndim))
    intersection = (pred * target).sum(dim=dims)
    denominator = pred.sum(dim=dims) + target.sum(dim=dims)
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def tissue_aware_sr_loss(pred, target, aux, config, hu_range):
    """Eqs. (17)–(23). Image fidelity, tissue residuals, and gate supervision."""
    hu_min, hu_max = hu_range
    hu_scale = hu_max - hu_min
    core, support, soft = _reference_tissues(
        target, config.sr_bone_threshold_hu, config.sr_tissue_temperature_hu,
        hu_min, hu_scale,
    )
    bone_pred = _window(pred, 200.0, 1500.0, hu_min, hu_scale)
    bone_target = _window(target, 200.0, 1500.0, hu_min, hu_scale)
    soft_pred = _window(pred, -150.0, 250.0, hu_min, hu_scale)
    soft_target = _window(target, -150.0, 250.0, hu_min, hu_scale)

    # Image fidelity, Eqs. (17)–(20).
    global_charb = _charbonnier(pred, target)
    bone_edge = _charbonnier(
        _gradient_magnitude(bone_pred), _gradient_magnitude(bone_target),
    )
    soft_intensity = _charbonnier(soft_pred, soft_target)
    image = global_charb + bone_edge + soft_intensity

    # Tissue residuals and gate supervision, Eqs. (21)–(22).
    target_residual = target - aux["x_base"]
    residual = (
        _charbonnier(aux["bone_delta"], target_residual, support)
        + _charbonnier(aux["soft_delta"], target_residual, soft)
    )
    predicted_core = aux["bone_core"]
    gate_loss = 0.5 * (
        F.binary_cross_entropy(predicted_core, core) + _soft_dice_loss(predicted_core, core)
    )

    return image + config.sr_residual_weight * residual + config.sr_gate_weight * gate_loss


def joint_loss(lrig_objective, sr_objective):
    """Eq. (12). Sum the LRIG and SR objectives."""
    return lrig_objective + sr_objective
