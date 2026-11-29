import pandas as pd

class Analyzer:
    """Provides basic descriptive analysis for a Dataset."""

    def __init__(self, dataset):
        self._dataset = dataset

    def _get_data(self):
        data = self._dataset.get_data()
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Dataset must provide a pandas DataFrame.")
        return data

    def _check_column(self, column):
        data = self._get_data()
        if column not in data.columns:
            raise ValueError(f"Column '{column}' does not exist.")
        return data[column]

    def _get_numeric_column(self, column):
        series = self._check_column(column)
        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(f"Column '{column}' must be numeric.")
        return series.dropna()

    def summarize(self):
        """Return descriptive statistics for numeric and categorical columns."""
        return self._get_data().describe(include="all")

    def mean(self, column):
        return self._get_numeric_column(column).mean()

    def median(self, column):
        return self._get_numeric_column(column).median()

    def min_value(self, column):
        return self._get_numeric_column(column).min()

    def max_value(self, column):
        return self._get_numeric_column(column).max()

    def value_counts(self, column):
        return self._check_column(column).value_counts()

    def unique_values(self, column):
        return self._check_column(column).unique().tolist()

