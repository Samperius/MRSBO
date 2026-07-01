import sys
import numpy as np
import torch
import pandas as pd
from botorch.acquisition import qLogExpectedImprovement, UpperConfidenceBound, qMaxValueEntropy
from botorch.optim import optimize_acqf_mixed, optimize_acqf
from botorch.models import MixedSingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior
from gpytorch.kernels import RBFKernel, ScaleKernel

from src.predictive_modeling.gp_modelling import CustomSingleTaskGP, train_GP_single_task
from src.utils.utils import StandardizeOutputs, NormalizeInputs
from src.AF.acquisition_functions import MRSBO, MaxMin_UCB, AdveRS2
from src.BO.metadata import DataType

class BayesianOptimizer:
    def __init__(self, opt_problem:object, 
                 AF_type:str, 
                 surrogate_type:str, 
                 train_X: torch.tensor, 
                 train_Y: torch.tensor, 
                 threshold: torch.tensor,
                 is_dynamic_threshold: bool,
                 AF_kwargs={}):
        
        self.opt_problem = opt_problem
        self.surrogate_type = surrogate_type
        self.mll = None
        self.surrogate = None
        self.train_X = train_X.double()
        self.train_Y = train_Y.double().reshape(-1,1)
        self.surrogate = self.init_surrogate()
        self.AF_type = AF_type
        self.threshold = threshold
        self.is_dynamic_threshold = is_dynamic_threshold
        self.AF_kwargs = AF_kwargs
        self.AF = None
        self.reported_point = None
        self.fall_back = []

    
    def init_surrogate(self):
        include_dims = range(self.opt_problem.n_cat, self.opt_problem.n_cat + self.opt_problem.n_con)
        self.normalizer = NormalizeInputs(x=self.train_X, include_dims=include_dims)
        self.standardizer = StandardizeOutputs(self.train_Y)

        train_X = self.normalizer.normalize_inputs(self.train_X)
        train_Y = self.standardizer.standardize_outputs(self.train_Y)

        if self.surrogate_type == "GP" and self.opt_problem.n_outputs == 1:
            cat_dims = torch.arange(0, self.opt_problem.n_cat)

            if self.opt_problem.n_cat > 0:
                self.surrogate = MixedSingleTaskGP(
                    train_X=train_X,
                    train_Y=train_Y,
                    cat_dims=cat_dims,
                )

            else:
                base_kernel = RBFKernel(
                    lengthscale_prior=self.opt_problem.problem_kwargs.get("lengthscale_prior"),
                )

                kernel = ScaleKernel(
                    base_kernel,
                    outputscale_prior=self.opt_problem.problem_kwargs.get("outputscale_prior"),
                )

                self.surrogate = CustomSingleTaskGP(
                    train_X=train_X,
                    train_Y=train_Y,
                    covar_module=kernel,
                )

                # Set noise
                self.surrogate.likelihood.noise = 1e-3
                self.surrogate.likelihood.noise_covar.raw_noise.requires_grad_(False)

                # Fix lengthscale if provided
                if self.opt_problem.problem_kwargs.get("lengthscale") is not None:
                    self.surrogate.covar_module.base_kernel.lengthscale = \
                        self.opt_problem.problem_kwargs["lengthscale"]
                    self.surrogate.covar_module.base_kernel.raw_lengthscale.requires_grad_(False)

                # Fix outputscale if provided
                if self.opt_problem.problem_kwargs.get("outputscale") is not None:
                    self.surrogate.covar_module.outputscale = \
                        self.opt_problem.problem_kwargs["outputscale"]
                    self.surrogate.covar_module.raw_outputscale.requires_grad_(False)

                if (
                    self.opt_problem.problem_kwargs.get("lengthscale") is None
                    or self.opt_problem.problem_kwargs.get("outputscale") is None
                ):
                    self.mll = ExactMarginalLogLikelihood(
                        self.surrogate.likelihood, self.surrogate
                    )

        train_GP_single_task(
            train_X=train_X,
            train_Y=train_Y,
            model=self.surrogate,
            likelihood=self.surrogate.likelihood,
            training_iterations=200,
        )
        return self.surrogate

    def update_surrogate(self):
        self.surrogate = self.init_surrogate() 
        self.surrogate.eval()
        self.define_bounds()

    def define_bounds(self):
        con_bounds = []
        cat_bounds = []
        for param in self.opt_problem.param_metadatas:
            if param.data_type == 'categorical':
                cat_bounds.append(torch.tensor([0, len(param.choices)-1]).reshape(2,1))

            if param.data_type == 'continuous':
                bound = torch.tensor(param.search_space).reshape(2,1)
                con_bounds.append(bound)

        con_bounds = torch.hstack(con_bounds).double()
        if len(cat_bounds)>0:
            cat_bounds = torch.hstack(cat_bounds)

        normalizer = NormalizeInputs(self.train_X[:,self.opt_problem.n_cat:])
        con_bounds = normalizer.normalize_inputs(con_bounds)


        if self.opt_problem.n_cat>0:
            self.bounds = torch.hstack([cat_bounds, con_bounds])
        else:
            self.bounds = con_bounds

    def generate_candidates(self, n_points):
        fixed_features_list = [{}]
        candidates, af =optimize_acqf(self.AF, 
                                            q = n_points, 
                                            bounds = self.bounds, 
                                            num_restarts=20,
                                            raw_samples=1024)
        
        candidates = self.normalizer.unnormalize_inputs(candidates)

        return candidates
    def create_grid(self, n_steps):
        grids = []
        for param in self.opt_problem.param_metadatas:
            if param.data_type == DataType.target:
                continue
            elif param.data_type == DataType.continuous:
                grid = torch.linspace(param.search_space[0], param.search_space[1], steps=n_steps)
            elif param.data_type == DataType.categorical:
                grid = torch.arange(param.n_cat_choices)
            grids.append(grid)
        
        x_grid = torch.stack(torch.meshgrid(*grids, indexing='ij'), dim=-1).reshape(-1, len(grids)).double()
        self.x_grid = x_grid
        x_grid_norm = self.normalizer.normalize_inputs(x_grid)
        self.x_grid_norm = x_grid_norm

    def grid_search_candidate(self):
        x_grid_norm = self.x_grid_norm
        x_grid = self.x_grid
        if self.AF_type == 'StableOpt':
            AF_values = self.AF(x_grid_norm.unsqueeze(1))
            AF_values = AF_values.detach()
            candidate_idx = torch.argmax(AF_values)
            candidate_adversarial_norm = self.AF.adversarially_perturbed(x_grid_norm[candidate_idx])
            candidate_adversarial = self.normalizer.unnormalize_inputs(candidate_adversarial_norm).detach()
            self.reported_point = x_grid[candidate_idx].unsqueeze(0)
            return x_grid, x_grid_norm, candidate_adversarial, AF_values
        
        elif self.AF_type == 'AdveRS2':
            AF_values = self.AF(x_grid_norm.unsqueeze(1))
            candidate_idx = torch.argmax(AF_values)
            candidate_unperturbed = x_grid_norm[candidate_idx]
            perturbation = (torch.rand_like(candidate_unperturbed)*2-1) * self.AF_kwargs['Advers2_epsilon_t']
            candidate_adversarial = candidate_unperturbed + perturbation
            candidate_adversarial = self.normalizer.unnormalize_inputs(candidate_adversarial).detach()
            self.reported_point = x_grid[candidate_idx].unsqueeze(0)
            return x_grid, x_grid_norm, candidate_adversarial, AF_values
                
        
        else:
            AF_values = self.AF(x_grid_norm.unsqueeze(1)).detach()
            candidate_idx = torch.argmax(AF_values)
            return x_grid, x_grid_norm, x_grid[candidate_idx], AF_values

    
    def predict(self, X=None, predict_training = True):
        if predict_training:
            X = self.normalizer.normalize_inputs(self.train_X)
        else:
            X = self.normalizer.normalize_inputs(X)

        pred = self.surrogate(X)
        pred_mean = pred.mean
        pred_mean = self.standardizer.unstandardize_outputs(pred_mean)
        return pred_mean

    def init_AF(self):
        if self.is_dynamic_threshold:
            if self.opt_problem.maximize:
                self.dynamic_threshold = min(self.threshold, self.train_Y.max().item()+10)
            else:
                self.dynamic_threshold = max(self.threshold, self.train_Y.min().item())
        else:
            self.dynamic_threshold = self.threshold

        if self.opt_problem.maximize:
            best_f = self.standardizer.standardize_outputs(torch.max(self.train_Y))
        else:
            best_f = self.standardizer.standardize_outputs(torch.min(self.train_Y))

        if self.AF_type == 'EI':
            self.AF = qLogExpectedImprovement(model=self.surrogate,best_f=best_f)
        
        elif self.AF_type =='MES':
            candidate_set = torch.rand(
                1000, self.bounds.size(1), device=self.bounds.device)
            candidate_set = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * candidate_set
            self.AF = qMaxValueEntropy(model=self.surrogate, candidate_set=candidate_set, maximize=self.opt_problem.maximize)

        elif self.AF_type == 'UCB':
            self.AF = UpperConfidenceBound(
                model=self.surrogate,
                beta=self.AF_kwargs["UCB_beta"] ** 2,
                maximize=self.opt_problem.maximize,
            )


        elif self.AF_type == 'MRSBO':
            try:
                self.AF = MRSBO(
                    model=self.surrogate,
                    bounds=self.bounds,
                    target=self.standardizer.standardize_outputs(self.dynamic_threshold),
                    level_set_base_samples=self.AF_kwargs["level_set_base_samples"],
                    max_value_samples=self.AF_kwargs["max_value_samples"],
                    n_basis=self.AF_kwargs['n_basis'],
                    split_samples=self.AF_kwargs['split_samples'],
                    mode=self.AF_kwargs['mode'],
                )
                mrsbo_success = self.AF.max_value_sampling_success
            except Exception as e:
                print(f'MRSBO init failed: {e}')
                mrsbo_success = False

            if not mrsbo_success:
                print('fallback to MES')
                self.fall_back.append(True)
                candidate_set = torch.rand(
                    1000, self.bounds.size(1), device=self.bounds.device)
                candidate_set = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * candidate_set
                self.AF = qMaxValueEntropy(model=self.surrogate, candidate_set=candidate_set, maximize=self.opt_problem.maximize)
            else:
                self.fall_back.append(False)


        elif self.AF_type in ['MaxMin_UCB', 'StableOpt']:
            self.AF = MaxMin_UCB(
                model=self.surrogate,
                beta=self.AF_kwargs["UCB_beta"] ** 2,
                maximize=self.opt_problem.maximize,
                stability_param=self.AF_kwargs["stability_param"],
                bounds=self.bounds,
            )


        elif self.AF_type == 'AdveRS2':
            self.AF = AdveRS2(
                model=self.surrogate,
                beta=torch.tensor([self.AF_kwargs["UCB_beta"] ** 2]),
                target=self.standardizer.standardize_outputs(self.dynamic_threshold),
                maximize=self.opt_problem.maximize,
                bounds=self.bounds,
            )
            if not self.AF.ucb_over_t:
                print('fallback to MES')
                self.fall_back.append(True)
                candidate_set = torch.rand(
                    1000, self.bounds.size(1), device=self.bounds.device)
                candidate_set = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * candidate_set
                self.AF = qMaxValueEntropy(model=self.surrogate, candidate_set=candidate_set, maximize=self.opt_problem.maximize)
            else:
                self.fall_back.append(False)
