import torch
from torch import Tensor
from typing import Optional
from botorch.acquisition.monte_carlo import MCAcquisitionFunction
from botorch.models.model import Model
from botorch.sampling.base import MCSampler
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils import t_batch_mode_transform

from src.AF.max_sampling_functions import RFF_max_sampler


class MRSBO(MCAcquisitionFunction):
    def __init__(
        self,
        model: Model,
        target: Optional[Tensor] = None,
        bounds: Optional[Tensor] = None,
        sampler: Optional[MCSampler] = None,
        maximize: bool = True,
        mode: str = "",
        level_set_base_samples: int = 200,
        max_value_samples: int = 200,
        n_basis: int = 200,
        split_samples: int = 0,
    ) -> None:

        super().__init__(model=model)

        if sampler is None:
            sampler = SobolQMCNormalSampler(
                sample_shape=torch.Size([522])
            )

        self.sampler = sampler
        self.maximize = maximize

        if bounds is not None:
            self.register_buffer("bounds", bounds)

        if target is not None:
            self.register_buffer("target", target)
        else:
            self.target = None

        self.level_set_base_samples = level_set_base_samples
        self.max_value_samples = max_value_samples
        self.n_basis = n_basis
        self.split_samples = split_samples
        self.all_max_min_dist_x = None
        self.all_max_min_dist_r = None
        self.f_X_star = None
        self.mode = mode
        efforts = 1
        max_efforts = 3
        self.max_value_sampling_success = False
        while efforts <= max_efforts and not self.max_value_sampling_success:
            if split_samples > 0:
                for _ in range(split_samples):
                    self.sample_maximizer_continuous(split=split_samples)
            else:
                self.sample_maximizer_continuous()
            if self.all_max_min_dist_r.mean()>1e-6:
                self.max_value_sampling_success = True
            efforts +=1

    def sample_maximizer_continuous(self, plot_debug= False, split=1):
        lower_bounds = self.bounds[0]
        upper_bounds = self.bounds[1]
        threshold = self.target
        outputscale = self.model.covar_module.outputscale
        lengthscale = self.model.covar_module.base_kernel.lengthscale

        rff_sampler = RFF_max_sampler(D=self.n_basis,
                            X_train=self.model.train_inputs[0],
                            Y_train=self.model.train_targets,
                            n_samples=torch.floor(self.max_value_samples / split).int().item(),
                            lower_bounds=lower_bounds,
                            upper_bounds=upper_bounds,
                            threshold=threshold,
                            lengthscale=lengthscale,
                            outputscale=outputscale)
        
        rff_sampler.posterior_weights(predict_samples = True)
        rff_sampler.sample_posterior_predictive()
        X_threshold, X_threshold_inial  = rff_sampler.locate_level_set(n_base_level_set_samples = self.level_set_base_samples)
        init_Xs = rff_sampler.initialize_maxmin()
        all_max_min_dist_x, all_max_min_dist_r, f_X_star = rff_sampler.maximize_min_dist_to_threshold()

        if self.all_max_min_dist_x is None and self.all_max_min_dist_r is None:
            self.all_max_min_dist_x = all_max_min_dist_x
            self.all_max_min_dist_r = all_max_min_dist_r
            self.f_X_star = f_X_star
        else:
            self.all_max_min_dist_x = torch.cat([all_max_min_dist_x, self.all_max_min_dist_x])
            self.all_max_min_dist_r = torch.cat([all_max_min_dist_r, self.all_max_min_dist_r])
            self.f_X_star = torch.cat([f_X_star, self.f_X_star])
        return
    

    @t_batch_mode_transform()
    def forward(self, X):
        f_posterior = self.model.posterior(X, observation_noise=False)
        y_posterior = self.model.posterior(X, observation_noise=True)

        mean_f = f_posterior.mean.squeeze(-2, -1)
        var_f = f_posterior.variance.squeeze(-2, -1).clamp_min(1e-12)
        sigma_f = torch.sqrt(var_f)

        mean_y = y_posterior.mean.squeeze(-2, -1)
        var_y = y_posterior.variance.squeeze(-2, -1).clamp_min(1e-12)
        sigma_y = torch.sqrt(var_y)

        dist_Y_x = torch.distributions.Normal(mean_y, sigma_y)
        H_Y_x = dist_Y_x.entropy()

        y_samples = self.get_posterior_samples(y_posterior).squeeze(-2, -1)
        if y_samples.dim() == 3 and y_samples.shape[0] == X.shape[0]:
            y_samples = y_samples.transpose(0, 1)

        log_p_Y_x = dist_Y_x.log_prob(y_samples)

        std_norm_f = torch.distributions.Normal(
            torch.zeros_like(mean_f),
            torch.ones_like(sigma_f),
        )
        p_f_over_t = std_norm_f.cdf((mean_f - self.target) / sigma_f).clamp_min(1e-12)

        u = mean_f + (var_f / var_y) * (y_samples - mean_f)
        s_sq = (var_f - (var_f * var_f) / var_y).clamp_min(1e-12)
        s = torch.sqrt(s_sq).unsqueeze(0)

        std_norm_u = torch.distributions.Normal(
            torch.zeros_like(u),
            torch.ones_like(u),
        )
        p_f_over_t_given_y = std_norm_u.cdf((u - self.target) / s).clamp_min(1e-12)

        Z = (p_f_over_t_given_y / p_f_over_t.unsqueeze(0)).clamp_min(1e-12)
        logZ = torch.log(Z)

        w_sum = Z.sum(dim=0, keepdim=True).clamp_min(1e-12)
        w_norm = Z / w_sum

        ref = self.all_max_min_dist_x.squeeze(1)
        ref = ref.unsqueeze(0).expand(X.shape[0], -1, -1)

        dist_to_maximizer = torch.cdist(X, ref)
        r = self.all_max_min_dist_r.view(1, 1, -1)
        in_region_mask = dist_to_maximizer <= r

        H_Y_x_cond = -(w_norm * (logZ + log_p_Y_x)).sum(dim=0)

        if H_Y_x.dim() == 1:
            H_Y_x = H_Y_x.unsqueeze(1)

        if H_Y_x_cond.dim() == 1:
            H_Y_x_cond = H_Y_x_cond.unsqueeze(1)

        H_Y_x_exp = H_Y_x.unsqueeze(-1).expand_as(in_region_mask)
        H_Y_x_cond_exp = H_Y_x_cond.unsqueeze(-1).expand_as(in_region_mask)

        conditional_H_y = torch.where(
            in_region_mask,
            H_Y_x_cond_exp,
            H_Y_x_exp,
        )

        IG = H_Y_x - conditional_H_y.mean(dim=2)
        IG_batch = IG.mean(dim=1).clamp(torch.tensor([0]))

        if not torch.isfinite(IG_batch).all() or torch.isnan(IG_batch).any():
            print("inf error in AF")
            return torch.zeros_like(IG_batch)

        return IG_batch

class MaxMin_UCB(MCAcquisitionFunction):
    def __init__(
        self,
        model: Model,
        bounds: torch.Tensor = None,
        beta: torch.Tensor = None,
        stability_param: torch.Tensor = None,
        sampler: Optional[MCSampler] = None,
        maximize: bool = True
    ) -> None:
        super().__init__(model=model)

        if sampler is None:
            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([512]))
        if bounds is not None:
            self.register_buffer("bounds", bounds)
        if beta is not None:
            self.register_buffer("beta", beta)
        if stability_param is not None:
            self.register_buffer("stability_param", stability_param)

        self.sampler = sampler
        self.maximize = maximize

    def max_min_opt(self, X, max_iter=100, lr=0.01):
        orig_X = X.detach()
        X_param = torch.nn.Parameter(X.clone().detach())
        optimizer = torch.optim.Adam([X_param], lr=lr)

        for i in range(max_iter):
            optimizer.zero_grad()

            f_posterior = self.model.posterior(X_param)
            mean = f_posterior.mean
            std = f_posterior.variance.sqrt()
            UCB = mean + torch.sqrt(self.beta) * std

            stability_loss = torch.relu(
                torch.norm(X_param - orig_X, dim=-1) - self.stability_param
            )
            
            loss = UCB.squeeze(-1) + 1e5*(stability_loss)

            loss.mean().backward()
            optimizer.step()

        final_post = self.model.posterior(X_param)
        final_UCB = final_post.mean.flatten() + torch.sqrt(self.beta) * final_post.variance.sqrt().flatten()
        return final_UCB.detach(), X_param
    
    def adversarially_perturbed(self, X, max_iter=100, lr=0.01):
        orig_X = X.detach()
        X_param = torch.nn.Parameter(X.clone().detach().unsqueeze(0))
        optimizer = torch.optim.Adam([X_param], lr=lr)

        for i in range(max_iter):
            optimizer.zero_grad()

            f_posterior = self.model.posterior(X_param)
            mean = f_posterior.mean
            std = f_posterior.variance.sqrt()
            LCB = mean - torch.sqrt(self.beta) * std

            stability_loss = torch.relu(
                torch.norm(X_param - orig_X, dim=-1) - self.stability_param
            )
            
            loss = LCB.squeeze(-1) + 1e5*(stability_loss)

            loss.mean().backward()
            optimizer.step()

        return X_param

    def compute_sampled_point(self, x):
        _, sampled = self.max_min_opt(x.unsqueeze(0))
        return sampled.detach()


    @t_batch_mode_transform()
    def forward(self, X):
        lower_bounds = self.bounds[0]
        upper_bounds = self.bounds[1]
        dist_to_lower, _ = (X - lower_bounds).min(dim=-1)
        dist_to_upper, _ = (upper_bounds - X).min(dim=-1)
        
        bound_mask = (dist_to_lower < self.stability_param) | (dist_to_upper < self.stability_param)

        UCB_min, self.X_min = self.max_min_opt(X)
        UCB_min = torch.where(bound_mask.squeeze(), 0, UCB_min)
        return UCB_min

class AdveRS2(MCAcquisitionFunction):
    def __init__(
        self,
        model: Model,
        bounds: torch.Tensor = None,
        beta: torch.Tensor = None,
        target: torch.Tensor = None,
        sampler: Optional[MCSampler] = None,
        maximize: bool = True
    ) -> None:
        super().__init__(model=model)

        if sampler is None:
            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([512]))
        if bounds is not None:
            self.register_buffer("bounds", bounds)
        if beta is not None:
            self.register_buffer("beta", beta)
        if target is not None:
            self.register_buffer("target", target)

        self.sampler = sampler
        self.maximize = maximize
        self.ucb_over_t = True
        self.init_unsatisficing_region()

    def init_unsatisficing_region(self, n_steps=50):
        grids = [torch.linspace(self.bounds[0,i], self.bounds[1,i], steps=n_steps) for i in range(self.bounds.shape[1])]
        x_grid = torch.stack(torch.meshgrid(*grids, indexing='ij'), dim=-1).reshape(-1, len(grids)).double()
        f_posterior = self.model.posterior(x_grid)
        mean = f_posterior.mean
        std = f_posterior.variance.sqrt()
        UCB = mean + torch.sqrt(self.beta) * std
        X_sub_mask = (UCB < self.target).flatten()
        self.X_sub = x_grid[X_sub_mask]
        if self.X_sub.numel() == 0:
            self.ucb_over_t = False


    @t_batch_mode_transform()
    def forward(self, X):
        f_posterior = self.model.posterior(X)
        mean = f_posterior.mean
        std = f_posterior.variance.sqrt()
        UCB = mean + torch.sqrt(self.beta) * std
        X = X.squeeze(-2)
        X_super_mask = (UCB >= self.target).flatten()
        X_super = X[X_super_mask]
        if X_super.numel() == 0:
            return torch.rand((X.shape[0],))
        if X.shape[-1]>2:
            dist_to_t = []
            batch_size=30
            batches = torch.ceil(torch.tensor([X_super.shape[0]/batch_size])).int()
            for i in range(0,batches):
                cdist = torch.cdist(X_super[i*batch_size:(i+1)*batch_size,:], self.X_sub )
                dist_to_t.append(cdist)
            dist_to_t = torch.cat(dist_to_t)
        else:
            dist_to_t = torch.cdist(X_super, self.X_sub)
        lower_bounds = self.bounds[0]
        upper_bounds = self.bounds[1]
        dist_to_lower, _ = (X_super - lower_bounds).min(dim=-1)
        dist_to_upper, _ = (upper_bounds - X_super).min(dim=-1)
        all_dist = torch.cat([dist_to_t, dist_to_lower.unsqueeze(-1), dist_to_upper.unsqueeze(-1)], dim=-1)
        min_dists, _ = all_dist.min(-1)
        
        AF = torch.zeros((X.shape[0]))
        AF[X_super_mask] = min_dists

        return AF
