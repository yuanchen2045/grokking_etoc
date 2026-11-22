"""KK warning implementations; the paper uses the public PredictionConfig defaults.

See docs/online_prediction.md for the streaming rule and paper evaluation.
"""
from .kk_warning import BurnInKKWarning, OnlineKKWarning, WarningConfig

__all__ = ['BurnInKKWarning', 'OnlineKKWarning', 'WarningConfig']
