"""Mix nearby low-frequency amplitudes across existing training pairs."""
import torch


def amplitude_window(side, device):
    y = torch.fft.fftfreq(side, device=device) * side
    x = torch.fft.rfftfreq(side, device=device) * side
    radius = (y[:, None].square() + x[None, :].square()).sqrt()
    # Preserve DC and high frequencies. Taper both edges of the band.
    return ((radius - 1) / 2).clamp(0, 1) * ((10 - radius) / 3).clamp(0, 1)


def mix_low_amplitude(pairs, window):
    shape = pairs.shape
    views = pairs.flatten(2, 3).float()
    spectrum = torch.fft.rfft2(views, norm='ortho')
    magnitude = spectrum.abs()
    other = magnitude.flip(1)
    relative = (other / magnitude.clamp_min(1e-3)).clamp(.5, 2)
    transform = 1 + .35 * window * (relative - 1)
    changed = torch.fft.irfft2(spectrum * transform, s=views.shape[-2:], norm='ortho')
    return changed.round().clamp(0, 255).to(torch.uint8).reshape(shape)
