"""
Prepare Real Pipeline Condition Monitoring Dataset (Oil Pipeline)
=================================================================
Wrapper forwarding to prepare_oil_dataset.py to integrate ALL real operational,
sensor, inspection, and incident datasets for Crude Oil Pipelines without synthetic data.
"""

from prepare_oil_dataset import prepare_oil_dataset

def prepare_real_dataset(data_dir="oil pipe/data", output_file="oil pipe/data/pipeline_condition_dataset.csv"):
    return prepare_oil_dataset(data_dir=data_dir, output_file=output_file)

if __name__ == "__main__":
    prepare_real_dataset()
