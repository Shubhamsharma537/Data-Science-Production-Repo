import pandas as pd
import logging
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DriftDetector:
    """
    Data and Target Drift Detection using Evidently AI.
    """
    def __init__(self, reference_data: pd.DataFrame):
        self.reference_data = reference_data

    def detect_drift(self, current_data: pd.DataFrame, report_path: str = "drift_report.html"):
        logger.info("Detecting data drift...")
        
        drift_report = Report(metrics=[
            DataDriftPreset(),
            TargetDriftPreset()
        ])
        
        drift_report.run(reference_data=self.reference_data, current_data=current_data)
        drift_report.save_html(report_path)
        
        logger.info(f"Drift report saved to {report_path}")
        return drift_report.as_dict()
