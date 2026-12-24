from SGTWrapper import PyStochasticGradientTree as StochasticGradientTree
from sklearn.base import BaseEstimator


class _SyncedParams(BaseEstimator):
    """BaseEstimator whose set_params also reaches the C++ model.

    The inherited version only assigns Python attributes. The C++ model kept its
    constructor values, so GridSearchCV scored the same settings every time.
    """

    def set_params(self, **params):
        old = self.get_params()
        super().set_params(**params)
        new = self.get_params()
        try:
            if not self.is_fit():
                # Not a constructor parameter here, so carry it over.
                lr = self.lr
                self.__init__(**new)
                self.set_learning_rate(lr)
            else:
                fixed = [k for k in new if k != "epochs" and new[k] is not old[k] and new[k] != old[k]]
                if fixed:
                    raise ValueError(
                        "cannot change %s on a trained tree; use sklearn.base.clone() "
                        "to get an untrained copy first" % ", ".join(fixed))
                self.setEpochs(new["epochs"])
        except Exception:
            for name, value in old.items():
                setattr(self, name, value)
            raise
        return self


class SGTClassifier(StochasticGradientTree):
    def __init__(self, objective=b"classification", bins=64, batch_size=200, epochs=20, m_lambda=0.1, gamma=1.0, upper_bounds=[], lower_bounds=[], learning_rate=1.0, max_depth=None, max_leaves=None):
        super().__init__(
            ob=objective,
            binNo=bins,
            batch_size=batch_size,
            epochNo=epochs,
            l=m_lambda,
            g=gamma,
            upper=upper_bounds,
            lower=lower_bounds,
            lr=learning_rate,
            max_depth=max_depth,
            max_leaves=max_leaves
            )
        self._estimator_type = 'classifier'
        self.objective=objective
        self.bins=bins
        self.batch_size=batch_size
        self.epochs=epochs
        self.m_lambda=m_lambda
        self.gamma=gamma
        self.upper_bounds=upper_bounds
        self.lower_bounds=lower_bounds
        self.max_depth=max_depth
        self.max_leaves=max_leaves
        self.lr = learning_rate

    # __copy__, __deepcopy__, __getstate__ and __setstate__ have been removed.
    # PyStochasticGradientTree.__reduce__ now serialises the C++ model and the
    # subclass __dict__, so copy, deepcopy and pickle all work by inheritance.
    # The old __deepcopy__ did `result = self` and mutated it in place, which
    # returned an alias rather than a copy.


class SGTRegressor(StochasticGradientTree):
    def __init__(self, objective=b"regression", bins=64, batch_size=200, epochs=20, m_lambda=0.1, gamma=1.0, upper_bounds=[], lower_bounds=[], learning_rate=1.0, max_depth=None, max_leaves=None):
        super().__init__(
            ob=objective,
            binNo=bins,
            batch_size=batch_size,
            epochNo=epochs,
            l=m_lambda,
            g=gamma,
            upper=upper_bounds,
            lower=lower_bounds,
            lr=learning_rate,
            max_depth=max_depth,
            max_leaves=max_leaves
            )
        self._estimator_type = 'regressor'
        self.objective=objective
        self.bins=bins
        self.batch_size=batch_size
        self.epochs=epochs
        self.m_lambda=m_lambda
        self.gamma=gamma
        self.upper_bounds=upper_bounds
        self.lower_bounds=lower_bounds
        self.max_depth=max_depth
        self.max_leaves=max_leaves
        self.lr = learning_rate


class StochasticGradientTreeClassifier(SGTClassifier, _SyncedParams):
    def __init__(self, objective=b"classification", bins=64, batch_size=200, epochs=20, m_lambda=0.1, gamma=1, upper_bounds=[], lower_bounds=[], max_depth=None, max_leaves=None):
        super().__init__(
            objective=objective,
            bins=bins,
            batch_size=batch_size,
            epochs=epochs,
            m_lambda=m_lambda,
            gamma=gamma,
            upper_bounds=upper_bounds,
            lower_bounds=lower_bounds,
            learning_rate=1.0,
            max_depth=max_depth,
            max_leaves=max_leaves
            )
        self.objective=objective
        self.bins=bins
        self.batch_size=batch_size
        self.epochs=epochs
        self.m_lambda=m_lambda
        self.gamma=gamma
        self.upper_bounds=upper_bounds
        self.lower_bounds=lower_bounds
        self.max_depth=max_depth
        self.max_leaves=max_leaves


class StochasticGradientTreeRegressor(SGTRegressor, _SyncedParams):
    def __init__(self, objective=b"regression", bins=64, batch_size=200, epochs=20, m_lambda=0.1, gamma=1, upper_bounds=[], lower_bounds=[], max_depth=None, max_leaves=None):
        super().__init__(
            objective=objective,
            bins=bins,
            batch_size=batch_size,
            epochs=epochs,
            m_lambda=m_lambda,
            gamma=gamma,
            upper_bounds=upper_bounds,
            lower_bounds=lower_bounds,
            learning_rate=1.0,
            max_depth=max_depth,
            max_leaves=max_leaves
            )
        self.objective=objective
        self.bins=bins
        self.batch_size=batch_size
        self.epochs=epochs
        self.m_lambda=m_lambda
        self.gamma=gamma
        self.upper_bounds=upper_bounds
        self.lower_bounds=lower_bounds
        self.max_depth=max_depth
        self.max_leaves=max_leaves
