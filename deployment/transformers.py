from sklearn.base import BaseEstimator, TransformerMixin


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """
    Imputes missing values in `cols` using the median of each `group_col` group,
    computed ONLY on the data passed to .fit() (i.e. training data).
    Falls back to the global training median if a group is missing in train
    or if a new group appears at transform time.
    """

    def __init__(self, group_col, cols):
        self.group_col = group_col
        self.cols = cols

    def fit(self, X, y=None):
        X = X.copy()
        # group medians computed only on the fit data (train)
        self.group_medians_ = X.groupby(self.group_col)[self.cols].median()
        self.global_medians_ = X[self.cols].median()
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            # map each row's group to that group's train-median for this column
            mapped = X[self.group_col].map(self.group_medians_[col])
            X[col] = X[col].fillna(mapped)
            # safety net: fill anything still missing with the global train median
            X[col] = X[col].fillna(self.global_medians_[col])
        return X


class RareTownGrouper(BaseEstimator, TransformerMixin):
    """
    Collapses rare Town values into their City, based on frequency
    computed ONLY on the training data.
    """

    def __init__(self, min_count=20):
        self.min_count = min_count

    def fit(self, X, y=None):
        town_counts = X["Town"].value_counts()
        self.rare_towns_ = town_counts[town_counts < self.min_count].index
        return self

    def transform(self, X):
        X = X.copy()
        X["Town_or_City"] = X["Town"].where(
            ~X["Town"].isin(self.rare_towns_), X["City"]
        )
        X = X.drop(columns=["Town", "City"])
        return X


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drops a fixed list of columns. Safe to include columns that may not
    exist in every input (e.g. for flexibility across dataset variants)."""

    def __init__(self, cols_to_drop):
        self.cols_to_drop = cols_to_drop

    def fit(self, X, y=None):
        return self  # nothing to learn, just needs to exist for Pipeline

    def transform(self, X):
        return X.drop(columns=[c for c in self.cols_to_drop if c in X.columns])
