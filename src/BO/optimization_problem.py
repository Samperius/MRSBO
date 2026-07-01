

from typing import List, Optional, Any, Callable, Dict
import torch
import numpy as np
from pydantic import BaseModel, Field, field_validator, computed_field
from enum import Enum
from src.BO.metadata import MetaData, DataType
from src.BO.metadata import DataType

class OptimizationProblem(BaseModel):
    param_metadatas: List[MetaData] = Field(default_factory=list, description="List of MetaData objects defining the problem variables")
    targets: List[MetaData] = Field(default_factory=list, description="List of MetaData objects defining the optimization targets")
    negate: bool = Field(default=True, description="Whether to maximize (True) or minimize (False) the objective")
    maximize: bool = Field(default=True, description="Whether to maximize (True) or minimize (False) the objective")
    n_outputs: int = Field(default=1, description="Number of output variables")
    evaluation_f: Optional[Callable] = Field(default=None, description="Function to evaluate solutions", exclude=True)
    problem_kwargs: Dict[str, Any] = Field(
            default_factory=dict,
            description="Dict of possible problem hyperparameters"
        )
    @computed_field
    @property
    def n_cat_choices(self) -> List[int]:
        n_cat_choices = []
        for metadata in self.param_metadatas:
            if metadata.data_type == DataType.categorical:
                n_cat_choices.append(metadata.n_cat_choices)
        return n_cat_choices
    
    @computed_field
    @property
    def n_con(self) -> int:
        if not self.param_metadatas:
            return 0
        
        n_con = 0
        for metadata in self.param_metadatas:
            if metadata.data_type == DataType.continuous:  
                n_con += 1
        return n_con
    
    @computed_field
    @property
    def n_cat(self) -> int:
        if not self.param_metadatas:
            return 0
        
        n_cat = 0
        for metadata in self.param_metadatas:
            if metadata.data_type == DataType.categorical: 
                n_cat += 1
        return n_cat
    
    @computed_field
    @property
    def n_ord(self) -> int:
        if not self.param_metadatas:
            return 0
        
        n_ord = 0
        for metadata in self.param_metadatas:
            if metadata.data_type == DataType.ordinal:
                n_ord += 1
        return n_ord
    
    
    @field_validator('n_outputs')
    @classmethod
    def validate_n_outputs(cls, v):
        if v < 1:
            raise ValueError("n_outputs must be at least 1")
        return v
    
    # Pydantic configuration
    model_config = {
        "arbitrary_types_allowed": True,  
        "validate_assignment": True,   
    }
    
    def set_evaluation_function(self, func: Callable) -> None:
        self.evaluation_f = func
    
    def evaluate(self, X: torch.Tensor) -> torch.Tensor:
        if X.ndim == 1:
            X=X.unsqueeze(0)
        
        if not isinstance(X, torch.Tensor):
            raise TypeError("Input X must be a torch tensor")
        Y = []
        for i in range(X.shape[0]):
            x = X[i, :].reshape(1,-1)
            result = self.evaluation_f(x)
            if not isinstance(result, torch.Tensor):
                result = torch.tensor(result)
            Y.append(result.view(1, -1))
        Y = torch.concat(Y, dim=0)
        

        if self.negate:
            Y = -Y
            
        return Y.double()
    
    def get_parameter_info(self, param_name):
        for param in self.param_metadatas:
            if param.parameter_name == param_name:
                return param

    def get_problem_info(self) -> Dict[str, Any]:
        return {
            'total_variables': self.n_con + self.n_cat + self.n_ord,
            'continuous_variables': self.n_con,
            'categorical_variables': self.n_cat,
            'ordinal_variables': self.n_ord,
            'maximize': self.maximize,
            'evaluation_function_set': self.evaluation_f is not None,
            'metadatas_configured': len(self.param_metadatas) > 0
        }
    
    def __str__(self) -> str:
        direction = "maximization" if self.maximize else "minimization"
        total_vars = self.n_con + self.n_cat + self.n_ord
        
        return (f"OptimizationProblem({direction}, {total_vars} variables: "
                f"{self.n_con} continuous, {self.n_cat} categorical, "
                f"{self.n_ord} ordinal)")