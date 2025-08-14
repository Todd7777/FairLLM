__version__ = "0.1.0"

from .lora import apply_group_lora, GroupLoRALinear
from .adversary import DemographicAdversary, grl
from .counterfactual import GroupPrototypes, make_counterfactual, counterfactual_kl
from .losses import CompositeLoss, equalized_odds_penalty, dro_group_risk
from .metrics import compute_group_metrics
from .trainer import FairTrainer
