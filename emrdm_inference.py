"""Mac/CPU inference for the official CUHK-CR1 EMRDM checkpoint.

ResidualEDMSampler, ResidualEDMScaling and EDMSigma2St are adapted from
Ly403/EMRDM commit 257d2a15e3572551ce40ab9d62cdded0346455e6 (AGPL-3.0).
Input and output use the authors' four-band RGB+NIR, [-1,1] convention.
"""

from pathlib import Path

import torch
import yaml

from emrdm_network import ImageTransformer


def load_model(checkpoint_path, device='mps', config_path=None):
    """Read only network tensors and EMA parameters from the authors' Lightning file."""
    if config_path is None:
        config_path = Path(__file__).parent / 'assets' / 'cuhk-cr1-test.yaml'
    config = yaml.safe_load(Path(config_path).read_text())['model']['params']
    network = ImageTransformer(**config['network_config']['params'])
    # Memory-map the archive: the training optimizer and evaluator are unnecessary.
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    prefix = 'model.diffusion_model.'
    weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    # The reference evaluates inside ema_scope: only trainable parameters get
    # EMA values. Rotary frequencies and Fourier features stay as normal buffers.
    if config['use_ema']:
        for key, _ in network.named_parameters():
            ema_key = 'model_ema.diffusion_model' + key.replace('.', '')
            weights[key] = state[ema_key]
    network.load_state_dict(weights, strict=True)
    network.test_config = config
    return network.eval().to(device)


def residual_denoise(network, noisy, cloudy, sigma, st, scaling):
    """Residual EDM input/output preconditioning (sigma and st are scalar tensors)."""
    sigma_data = scaling['sigma_input']
    sigma_mu_square = (((1 - st) / st) * scaling['sigma_mu']) ** 2
    covariance = scaling.get('sigma_cov', .9) * (1 - st) / st
    total = sigma.square() + sigma_data**2 + sigma_mu_square + 2 * covariance
    c_skip = (sigma_data**2 + covariance) / total
    c_out = (((sigma.square() + sigma_mu_square) * sigma_data**2 - covariance.square()) / total).sqrt()
    c_in = 1 / total.sqrt()
    time = (.25 * sigma.log()).expand(noisy.shape[0])
    pred = network(torch.cat((noisy * c_in, cloudy), dim=1), time)
    return pred * c_out + noisy * c_skip


@torch.inference_mode()
def restore(model, cloudy, seed=3407, *, return_trace=False, num_steps=None):
    """Run the authors' configured residual Euler sampler; result is not clipped.

    Noise is generated on a seeded CPU generator so CPU and MPS receive the
    same inputs. CUDA and CPU random number streams may differ.

    With return_trace=True also return the initial image-domain state and one
    record per Euler update. Input states are captured immediately after churn.
    num_steps overrides the test schedule only for this run. Each record contains the denoiser's clean estimate
    at sigma_hat and the updated state at sigma_to in image units (s * x).
    Trace tensors are unclipped CPU snapshots. The final state has s(0) = 1.
    """
    if cloudy.ndim != 4 or cloudy.shape[1] != 4 or not cloudy.is_floating_point():
        raise ValueError("Expected a floating-point [batch, 4, height, width] tensor in RGB+NIR order.")
    if min(cloudy.shape[-2:]) < 16 or any(size % 8 for size in cloudy.shape[-2:]):
        raise ValueError("Height and width must both be at least 16 and divisible by 8.")
    device = next(model.parameters()).device
    cloudy = cloudy.to(device=device, dtype=torch.float32)
    if not torch.isfinite(cloudy).all():
        raise ValueError("The input contains NaN or infinity.")
    config = model.test_config
    alpha = config['sigma_st_config']['params']['alpha']
    scaling = config['denoiser_config']['params']['scaling_config']['params']
    sampler = config['sampler_config']['params']
    discretizer = sampler['discretization_config']['params']
    if num_steps is None:
        num_steps = sampler['num_steps']
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError("num_steps must be a positive integer.")
    rho = discretizer.get('rho', 7.)
    lo = discretizer['sigma_min'] ** (1 / rho)
    hi = discretizer['sigma_max'] ** (1 / rho)
    ramp = torch.linspace(0, 1, num_steps, device=device)
    sigmas = torch.cat(((hi + ramp * (lo - hi)) ** rho, ramp.new_zeros(1)))

    rng = torch.Generator(device='cpu').manual_seed(seed)
    def noise():
        return torch.randn(cloudy.shape, generator=rng, dtype=torch.float32).to(device)
    def sigma_to_st(sigma):
        return 1 / (1 + alpha * sigma)

    st = sigma_to_st(sigmas[0])
    x = ((1 - st) / st) * cloudy + sigmas[0] * noise()
    if return_trace:
        initial_state = (st * x).detach().cpu()
        steps = []
    for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        use_churn = sampler['s_tmin'] <= sigma.item() <= sampler['s_tmax']
        gamma = sampler['s_churn'] / num_steps if use_churn else 0.
        sigma_hat = sigma * (1 + gamma)
        st, st_hat = sigma_to_st(sigma), sigma_to_st(sigma_hat)
        if gamma > 0:
            eps = noise() * sampler['s_noise']
            x = x + ((1-st_hat)/st_hat - (1-st)/st) * cloudy + eps * (sigma_hat**2 - sigma**2).sqrt()
        if return_trace:
            # Image-unit view of the noisy state; the denoiser additionally conditions on cloudy.
            input_state = (st_hat * x).detach().cpu()
        denoised = residual_denoise(model, x, cloudy, sigma_hat, st_hat, scaling)
        st_derivative = -alpha / (1 + alpha * sigma_hat) ** 2
        direction = (-st_derivative / st_hat**2) * cloudy - (denoised + (1-st_hat)/st_hat * cloudy - x) / sigma_hat
        x = x + (next_sigma - sigma_hat) * direction
        if return_trace:
            steps.append({
                "step": len(steps) + 1,
                "sigma_from": sigma.item(),
                "sigma_hat": sigma_hat.item(),
                "sigma_to": next_sigma.item(),
                "input": input_state,
                "state": (sigma_to_st(next_sigma) * x).detach().cpu(),
                "estimate": denoised.detach().cpu(),
            })
    if return_trace:
        return x, initial_state, steps
    return x
