
import argparse
import torch
from scipy.stats import qmc
from src.BO.optimization_problem import OptimizationProblem, MetaData
from botorch.test_functions.synthetic import Branin, Hartmann
from gpytorch.priors import GammaPrior
from src.BO.bayesian_optimizer import BayesianOptimizer
from src.test_functions.gaussian_mixtures import GaussianMixtureDenseTestFunction
from src.test_functions.robot_pushing import RobotPushing
from src.BO.simulation import Simulation
from src.utils.utils import af_specific_suffix, build_save_path, create_save_path_os, save_config
from src.utils.config import load_config

def main():
    parser = argparse.ArgumentParser(
        description="Run Bayesian Optimization Experiment"
    )

    # ------------------ Core ------------------
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--surrogate", type=str, default="GP")

    parser.add_argument(
        "--af",
        type=str,
        default="MRSBO",
        choices=[
            "MES",
            "UCB",
            "StableOpt",
            "MaxMin_UCB",
            "MRSBO",
            "AdveRS2",
        ],
    )

    # ------------------ Problem setup ------------------
    parser.add_argument("--function", type=str, default="Branin")
    parser.add_argument("--threshold", type=float, default=-20)
    parser.add_argument("--n_iterations", type=int, default=20)
    parser.add_argument("--n_initial_points", type=int, default=5)

    # ------------------ Boolean flags ------------------
    parser.add_argument("--maximize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dynamic_threshold", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continuous_AF_opt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continuous_regret", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n_threads", type=int, default=10)

    parser.add_argument(
        "--initial_sampler",
        type=str,
        default="random",
        choices=["random", "sobol", "lhs"],
    )

    # ------------------ AF-specific ------------------
    parser.add_argument("--stability_parameter", type=float, default=0.17)
    parser.add_argument("--ucb_beta", type=float, default=2.0)
    parser.add_argument("--advers2_epsilon_t", type=float, default=.25)

    # ------------------ MRSBO-specific ------------------
    parser.add_argument("--mrsbo_level_set_base_samples", type=int, default=100)
    parser.add_argument("--mrsbo_max_value_samples", type=int, default=100)
    parser.add_argument("--mrsbo_n_basis", type=int, default=100)
    parser.add_argument("--mrsbo_split_samples", type=int, default=1)
    parser.add_argument("--mrsbo_mode", type=str, default="noisy_IG")

    cfg = load_config(config_path="config.yaml")
    args = parser.parse_args()
    base_save_path = cfg['paths']['base_save_path']
    suffix = af_specific_suffix(args)
    save_path = build_save_path(args, base_save_path)
    if suffix is not None:
        save_path = save_path / suffix
    create_save_path_os(save_path)
    save_config(args, save_path)

    def build_af_kwargs(args):
        if args.af in ["StableOpt", "MaxMin_UCB"]:
            return {
                "UCB_beta": torch.tensor([args.ucb_beta]),
                "stability_param": torch.tensor([args.stability_parameter]),
            }

        elif args.af == "MRSBO":
            return {
                "level_set_base_samples": torch.tensor([args.mrsbo_level_set_base_samples]),
                "max_value_samples": torch.tensor([args.mrsbo_max_value_samples]),
                'n_basis': torch.tensor([args.mrsbo_n_basis]),
                'split_samples': torch.tensor([args.mrsbo_split_samples]),
                'mode': args.mrsbo_mode,
            }

        elif args.af == "UCB":
            return {
                "UCB_beta": torch.tensor([args.ucb_beta]),
            }

        elif args.af == "AdveRS2":
            return {
                "UCB_beta": torch.tensor([args.ucb_beta]),
                "Advers2_epsilon_t": torch.tensor([args.advers2_epsilon_t]),
            }
        else:
            return {}

    print('AF: ', args.af, 'visual: ', args.visualize)
    AF_kwargs = build_af_kwargs(args)
    torch.set_num_threads(args.n_threads)
    torch.manual_seed(args.seed)

    if args.initial_sampler == 'random':
        print('random init, seed: ', args.seed)
        def sampler_factory(dim):
            return lambda n: torch.rand(n, dim)

    elif args.initial_sampler == 'sobol':
        print('sobol init, seed: ', args.seed)
        def sampler_factory(dim):
            engine = torch.quasirandom.SobolEngine(dim, seed=args.seed)
            return lambda n: engine.draw(n).to(dtype=torch.float32)

    elif args.initial_sampler == 'lhs':
        print('lhs init, seed: ', args.seed)
        def sampler_factory(dim):
            engine = qmc.LatinHypercube(d=dim, seed=args.seed)
            return lambda n: torch.tensor(
                engine.random(n), dtype=torch.float32
            )

    # Target metadata
    problem_kwargs = {}
    problem_kwargs["outputscale"] = None
    problem_kwargs["lengthscale"] = None

    target = MetaData(parameter_name="Y", data_type="target")

    # Test function and parameters
    if args.function == "Branin":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=3.0, rate=2.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=1., rate=4.)
        args.negate = True
        dim = 2
        sampler = sampler_factory(dim)
        problem_object = Branin()
        test_function = problem_object._evaluate_true
        bounds = torch.tensor(problem_object._bounds).T
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "Hartmann6D":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=11., rate=10.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=6.0, rate=17.)
        args.negate = True
        dim = 6
        sampler = sampler_factory(dim)
        problem_object = Hartmann(dim=dim)
        test_function = problem_object._evaluate_true
        bounds = torch.tensor(problem_object._bounds).T
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "Hartmann4D":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=11., rate=10.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=6.0, rate=17.)
        args.negate = True
        dim = 4
        sampler = sampler_factory(dim)
        problem_object = Hartmann(dim=dim)
        test_function = problem_object._evaluate_true
        bounds = torch.tensor(problem_object._bounds).T
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "Hartmann3D":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=11., rate=10.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=6.0, rate=17.)
        args.negate = True
        dim = 3
        sampler = sampler_factory(dim)
        problem_object = Hartmann(dim=dim)
        test_function = problem_object._evaluate_true
        bounds = torch.tensor(problem_object._bounds).T
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "GaussianMixtureDense6D":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=11., rate=10.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=6.0, rate=17.)
        args.negate = False
        dim = 6
        sampler = sampler_factory(dim)
        function_object = GaussianMixtureDenseTestFunction(dim=dim, mode="multi_mode")
        test_function = function_object.evaluate
        bounds = torch.tensor(function_object.bounds)
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "GaussianMixtureDense4D":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=11., rate=10.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=6.0, rate=17.)
        args.negate = False
        dim = 4
        sampler = sampler_factory(dim)
        function_object = GaussianMixtureDenseTestFunction(dim=dim, mode="multi_mode")
        test_function = function_object.evaluate
        bounds = torch.tensor(function_object.bounds)
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "GaussianMixtureDense3D":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=11., rate=10.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=6.0, rate=17.)
        args.negate = False
        dim = 3
        sampler = sampler_factory(dim)
        function_object = GaussianMixtureDenseTestFunction(dim=dim, mode="multi_mode")
        test_function = function_object.evaluate
        bounds = torch.tensor(function_object.bounds)
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "GaussianMixtureDense2D":
        args.negate = False
        dim = 2
        sampler = sampler_factory(dim)
        function_object = GaussianMixtureDenseTestFunction(mode="multi_mode")
        test_function = function_object.evaluate
        bounds = torch.tensor(function_object.bounds)
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    elif args.function == "robot_push_3d":
        problem_kwargs["outputscale_prior"] = GammaPrior(concentration=3.0, rate=2.)
        problem_kwargs["lengthscale_prior"] = GammaPrior(concentration=3.0, rate=19.)
        args.negate = False
        dim = 3
        sampler = sampler_factory(dim)
        robot_object = RobotPushing()
        test_function = robot_object.evaluate
        bounds = torch.tensor([[-5, 5],
                                [-5, 5],
                                [1, 30]]).T
        scale = bounds[1,:]-bounds[0,:]
        X = sampler(args.n_initial_points)*scale + bounds[0,:]
        param_metadatas = [MetaData(parameter_name=f"X_{i}", data_type="continuous", search_space=(bounds[0,i], bounds[1,i])) for i in range(dim)]+[target]

    # Define optimization problem
    opt_problem = OptimizationProblem(
        param_metadatas=param_metadatas,
        problem_kwargs=problem_kwargs,
        evaluation_f=test_function,
        maximize=args.maximize,
        negate=args.negate,
    )

    # Initial data
    Y = opt_problem.evaluate(X)
    print(opt_problem)

    # Optimizer
    optimizer = BayesianOptimizer(
        opt_problem=opt_problem,
        surrogate_type=args.surrogate,
        AF_type=args.af,
        train_X=X,
        train_Y=Y,
        threshold=args.threshold,
        is_dynamic_threshold=args.dynamic_threshold,
        AF_kwargs=AF_kwargs,
    )

    # Run simulation
    simulation = Simulation(
        optimizer=optimizer,
        save_path=save_path,
        args=args,
        bounds=bounds,
    )

    simulation.run_BO(args.n_iterations, batch_size=1, visualize=args.visualize)


if __name__ == "__main__":
    main()
