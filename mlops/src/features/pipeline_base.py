"""Prepare application-only raw inputs without fitting transformations."""
from src.config import ROOT
from src.features.pipeline import FeatureEngineeringPipeline as FullPipeline


class FeatureEngineeringPipeline(FullPipeline):
    def __init__(self, use_cache=True):
        super().__init__(use_cache=use_cache)
        self.base = True
        self.output_dir = ROOT / 'data' / 'processed_base'


if __name__ == '__main__':
    FeatureEngineeringPipeline().run()
