import gpytorch
import torch
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.means import ConstantMean
from gpytorch.priors import GammaPrior
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.constraints import GreaterThan
from botorch.models.gp_regression import SingleTaskGP


def train_GP_single_task(train_X, train_Y, model, likelihood, training_iterations, track_params=False):
    if train_Y.dim() > 1:
        if train_Y.shape[1] == 1:
            train_Y = train_Y.squeeze(-1)
        else:
            raise ValueError(f"train_y has shape {train_Y.shape}. For single-task GP, train_y should be 1D or have shape (n, 1)")
    
    model.train()
    likelihood.train()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)  
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    
    for i in range(training_iterations):
        optimizer.zero_grad()
        output = model(train_X)
        loss = -mll(output, train_Y)
        
        if loss.dim() > 0:
            loss = loss.sum()
            
        loss.backward()
        optimizer.step()
        
        if (i + 1) % 20 == 0:
            print('Iter %d/%d - Loss: %.3f' % (i + 1, training_iterations, loss.item()))
            if track_params:
                data_length_scales = model.covar_module.base_kernel.rbf_kernel.lengthscale
                spatial_length_scales = model.covar_module.base_kernel.base_kernel_cartesian.lengthscale
                noise = likelihood.noise
                print(f'length scales {data_length_scales}')
                print(f'spatial length scales {spatial_length_scales}')
                print(f'noise {noise}')

    return model



class CustomSingleTaskGP(SingleTaskGP):
    def __init__(self, train_X, train_Y, covar_module = None):
        # Define likelihood
        likelihood = GaussianLikelihood(
            noise_constraint=GreaterThan(1e-6)
        )
        likelihood.noise_covar.register_prior(
            "noise_prior",
            GammaPrior(1.1, 0.05),
            lambda m: m.noise
        )
        
        # Define covariance module
        if covar_module is None:
            covar_module = ScaleKernel(
                RBFKernel(
                    nu=2.5,
                    ard_num_dims=None, #train_X.shape[-1],
                    lengthscale_constraint=GreaterThan(1e-4)
                ),
                outputscale_constraint=GreaterThan(1e-4)
            )
            
            covar_module.base_kernel.register_prior(
                "lengthscale_prior",
                GammaPrior(3.0, 6.0),
                lambda m: m.lengthscale
            )
            covar_module.register_prior(
            "outputscale_prior",
            GammaPrior(2.0, 0.15),
            lambda m: m.outputscale
        )
                

        # Initialize parent class
        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            likelihood=likelihood,
            covar_module=covar_module
        )
        self.likelihood = likelihood
        # Optionally modify mean module
        self.mean_module = ConstantMean()

