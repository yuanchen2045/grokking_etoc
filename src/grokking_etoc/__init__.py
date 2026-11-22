"""ETOC measurements and training-prefix change-time estimates."""
from .change_points import ChangePoint, fit_change_point, sustained_accuracy_time
from .monitor import ETOCMonitor, SignalMonitor
from .adapters import capture_qk
from .observables import coherent_gram, temporal_qk, same_step_kk
from .geometry import lift_qk, make_key_pairs, same_step_kk_pairs
from .decision import DecisionConfig, OnlineDecisionRule
from .localization import locate_grokking
from .stability import StabilityConfig, StableIntervalTracker
from .stable_localization import locate_stable_grokking
from .prediction import OnlineGrokkingPredictor, PredictionConfig
from .traces import load_trace
from .plotting import export_figures

__version__ = "0.1.0.dev8"
__all__ = ["ChangePoint", "ETOCMonitor", "SignalMonitor", "capture_qk",
           "fit_change_point", "sustained_accuracy_time", "coherent_gram",
           "temporal_qk", "same_step_kk", "lift_qk", "make_key_pairs",
           "same_step_kk_pairs", "DecisionConfig", "OnlineDecisionRule", "locate_grokking",
           "StabilityConfig", "StableIntervalTracker", "locate_stable_grokking",
           "OnlineGrokkingPredictor", "PredictionConfig", "load_trace", "export_figures"]
