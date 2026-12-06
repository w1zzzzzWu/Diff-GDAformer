import logging
import torch
import torch.nn as nn
import numpy as np

from functools import partial

from ldm.util import exists, default
from ldm.util2 import make_beta_schedule, extract_into_tensor, noise_like


class DDPM(nn.Module):
    # classic DDPM with Gaussian diffusion, in the compressed prior-feature space
    def __init__(self,
                 denoise,
                 pen_s2,
                 timesteps=1000,
                 beta_schedule="linear",
                 image_size=256,
                 n_feats=128,
                 clip_denoised=False,
                 linear_start=1e-4,
                 linear_end=2e-2,
                 cosine_s=8e-3,
                 given_betas=None,
                 v_posterior=0.,  # weight for choosing posterior variance as sigma = (1-v) * beta_tilde + v * beta
                 l_simple_weight=1.,
                 parameterization="x0",  # all assuming fixed variance schedules
                 ):
        super().__init__()
        assert parameterization in ["eps", "x0"], 'currently only supporting "eps" and "x0"'
        self.parameterization = parameterization
        print(f"{self.__class__.__name__}: Running in {self.parameterization}-prediction mode")
        # self.cond_stage_model = None
        self.clip_denoised = clip_denoised
        self.image_size = image_size  # try conv?
        self.channels = n_feats
        self.model = denoise
        self.pen_s2 = pen_s2

        self.v_posterior = v_posterior
        self.l_simple_weight = l_simple_weight

        self.register_schedule(given_betas=given_betas, beta_schedule=beta_schedule, timesteps=timesteps,
                               linear_start=linear_start, linear_end=linear_end, cosine_s=cosine_s)


    def register_schedule(self, given_betas=None, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
        if exists(given_betas):
            betas = given_betas
        else:
            betas = make_beta_schedule(beta_schedule, timesteps, linear_start=linear_start, linear_end=linear_end,
                                       cosine_s=cosine_s)
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, 'alphas have to be defined for each timestep'

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (1 - self.v_posterior) * betas * (1. - alphas_cumprod_prev) / (
                    1. - alphas_cumprod) + self.v_posterior * betas
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def q_mean_variance(self, Z, t):
        """
        Get the distribution q(x_t | x_0).
        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = (extract_into_tensor(self.sqrt_alphas_cumprod, t, Z.shape) * Z)
        variance = extract_into_tensor(1.0 - self.alphas_cumprod, t, Z.shape)
        log_variance = extract_into_tensor(self.log_one_minus_alphas_cumprod, t, Z.shape)
        return mean, variance, log_variance

    def predict_start_from_noise(self, Z_t, t, noise):
        return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, Z_t.shape) * Z_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, Z_t.shape) * noise
        )

    def q_posterior(self, Z, Z_t, t):
        posterior_mean = (
                extract_into_tensor(self.posterior_mean_coef1, t, Z_t.shape) * Z +
                extract_into_tensor(self.posterior_mean_coef2, t, Z_t.shape) * Z_t
        )
        posterior_variance = extract_into_tensor(self.posterior_variance, t, Z_t.shape)
        posterior_log_variance_clipped = extract_into_tensor(self.posterior_log_variance_clipped, t, Z_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, Z_t, t, D, clip_denoised: bool):
        model_out = self.model(Z_t, t, D)
        if self.parameterization == "eps":
            Z_recon = self.predict_start_from_noise(Z_t, t=t, noise=model_out)
        elif self.parameterization == "x0":
            Z_recon = model_out
        if clip_denoised:
            Z_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(Z=Z_recon, Z_t=Z_t, t=t)
        return model_mean, posterior_variance, posterior_log_variance, model_out

    def p_sample(self, Z_t, t, D, clip_denoised=True, repeat_noise=False):
        b, *_, device = *Z_t.shape, Z_t.device
        model_mean, _, model_log_variance, predicted_noise = self.p_mean_variance(Z_t=Z_t, t=t, D=D, clip_denoised=clip_denoised)
        noise = noise_like(Z_t.shape, device, repeat_noise)
        #noise = 0
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(Z_t.shape) - 1)))
        return model_mean , predicted_noise
        #return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise, predicted_noise

    def q_sample(self, Z, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(Z))
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, Z.shape) * Z +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, Z.shape) * noise)

    def forward(self, img, Z=None):
        # b, c, h, w, device, img_size, = *x.shape, x.device, self.image_size
        # assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        device = self.betas.device
        b=img.shape[0]
        if self.training:
            Z_hat_list = []
            t= torch.full((b,), self.num_timesteps-1,  device=device, dtype=torch.long)
            noise = torch.randn_like(Z)
            x_noisy = self.q_sample(Z=Z, t=t, noise=noise)
            deg_prep = x_noisy
            D = self.pen_s2(img)
            
            for i in reversed(range(0, self.num_timesteps)):
                deg_prep, predicted_noise = self.p_sample(deg_prep, torch.full((b,), i,  device=device, dtype=torch.long), D,
                                clip_denoised=self.clip_denoised)
                Z_hat_list.append(deg_prep)
            return deg_prep, Z_hat_list
        else:       
            shape=(img.shape[0],self.channels*4)
            x_noisy = torch.randn(shape, device=device)
            D = self.pen_s2(img)
            deg_prep = x_noisy
            for i in reversed(range(0, self.num_timesteps)):
                deg_prep, _ = self.p_sample(deg_prep, torch.full((b,), i,  device=device, dtype=torch.long), D,
                                clip_denoised=self.clip_denoised)
            return deg_prep



