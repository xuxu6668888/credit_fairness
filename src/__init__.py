"""
金融公平性分析項目
"""

from .data_loader import load_data, load_german_credit
from .preprocessing import preprocess_data
from .models import train_all_baselines, evaluate_model
# from .fairness_metrics import calculate_all_fairness_metrics
from .counterfactual import counterfactual_fairness_test
from .postprocessing import apply_fairness_postprocessing

__version__ = '1.0.0'

