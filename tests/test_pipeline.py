import pytest
import pandas as pd
import numpy as np
from src.pipeline.data_processor import DataProcessor

@pytest.fixture
def mock_df():
    return pd.DataFrame({
        'Tenure': [1, 10, 20],
        'MonthlyCharges': [20.0, 50.0, 100.0],
        'Contract': ['Month-to-month', 'One year', 'Two year'],
        'Churn': [0, 1, 0]
    })

def test_data_processor_fit_transform(mock_df):
    processor = DataProcessor(target_col='Churn')
    X, y = processor.fit_transform(mock_df)
    
    assert X.shape[0] == 3
    assert len(y) == 3
    assert X.shape[1] > 0 # Should have processed columns

def test_data_processor_transform_without_fit(mock_df):
    processor = DataProcessor(target_col='Churn')
    with pytest.raises(ValueError, match="Preprocessor has not been fitted yet"):
        processor.transform(mock_df)
