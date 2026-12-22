"""Detector registry. Add new detectors to REGISTRY to make them selectable."""
from .academic import HDDDM, HRDD, MD3, RiverErrorDetector
from .base import Detector, RandomBaseline, TwoSampleDetector
from .kernel import EnergyDetector, MMDDetector
from .lhrd import LHRD
from .two_sample import EvidentlyDetector, FeatureRankDetector, KSBonferroni

REGISTRY = {
    "HRDD": HRDD,
    "FeatRank": FeatureRankDetector,
    "KS-Bonf": KSBonferroni,
    "HDDDM": HDDDM,
    "MD3": MD3,
    "ADWIN": lambda: RiverErrorDetector("ADWIN"),
    "DDM": lambda: RiverErrorDetector("DDM"),
    "EDDM": lambda: RiverErrorDetector("EDDM"),
    "Evidently-default": lambda: EvidentlyDetector(0.5, label="default"),
    "Evidently-any": lambda: EvidentlyDetector(1e-9, label="any-feature"),
    "Random": RandomBaseline,
    # proposed method and its ablations
    "LHRD": LHRD,
    "LHRD-noPairs": lambda: LHRD(use_pairs=False, name="LHRD-noPairs"),
    "LHRD-noDisp": lambda: LHRD(use_dispersion=False, name="LHRD-noDisp"),
    "LHRD-noCUSUM": lambda: LHRD(use_cusum=False, name="LHRD-noCUSUM"),
    "LHRD-adaptiveRewarm": lambda: LHRD(adaptive_rewarm=True, name="LHRD-adaptiveRewarm"),
    "LHRD-ep10": lambda: LHRD(episode=10, name="LHRD-ep10"),
    "LHRD-noPairs-ep10": lambda: LHRD(use_pairs=False, episode=10, name="LHRD-noPairs-ep10"),
    "MMD": MMDDetector,
    "Energy": EnergyDetector,
}
ABLATION = ["LHRD", "LHRD-noPairs", "LHRD-noDisp", "LHRD-noCUSUM", "LHRD-adaptiveRewarm"]

DEFAULT = ["HRDD", "FeatRank", "KS-Bonf", "HDDDM", "MD3", "ADWIN", "DDM", "EDDM", "Random"]
EVIDENTLY = ["Evidently-default", "Evidently-any"]
