# distutils: language = c++
from libcpp.vector cimport vector
from libcpp.string cimport string
import numpy as np

cdef extern from "utils/StochasticGradientTree.hpp":
    cdef cppclass StochasticGradientTree:
        string obType
        int bins
        int batchSize
        int epochs
        double mLambda
        double gamma
        vector[double] upper_bounds
        vector[double] lower_bounds
        double learning_rate
        StochasticGradientTree() except +
        StochasticGradientTree(string, int, int, int, double, double, vector[double], vector[double], double, int, int) except +
        int getEpochs()
        void setEpochs(int)
        int getBins()
        void setBins(int)
        void setFit(int)
        int getFit()
        void setTrainBatchSize(int)
        int getTrainBatchSize()
        void setLambda(double)
        double getLambda()
        void setGamma(double)
        double getGamma()
        int getDepth()
        int getTotalNodes()
        int getMaxDepth()
        int getMaxLeaves()
        void setLearningRate(double)
        void setBounds(vector[double], vector[double])
        int getIsFit()
        int getClassifierType()
        vector[vector[int]] createFeatures(vector[vector[double]], vector[double], vector[double]) except +
        void train(vector[int], double) except +
        void fit(vector[vector[double]], vector[double]) except +
        vector[vector[double]] predictProba(vector[vector[double]]) except +
        string serialize() except +
        void deserialize(string) except +


def _sgt_rebuild(cls, bytes state, object attrs):
    """Reconstruct an instance from a serialised C++ state blob.

    Kept at module level so that pickle can find it. `attrs` carries the
    __dict__ of Python-level subclasses (sklearn wants those for get_params).
    """
    cdef PyStochasticGradientTree obj = cls.__new__(cls)
    obj._load(state)
    if hasattr(obj, "__dict__"):
        obj.__dict__.update(obj._params_from_state())
        if attrs:
            obj.__dict__.update(attrs)
    return obj


def _limit(name, value):
    """Convert an optional growth limit to the C++ convention (0 = unlimited)."""
    if value is None:
        return 0
    if value < 1:
        raise ValueError("%s must be None or at least 1, got %r" % (name, value))
    return value


cdef class PyStochasticGradientTree:
    cdef StochasticGradientTree *_thisptr
    # Not `public`: subclasses keep their own batch_size/lr in __dict__, and a C
    # property would return a new int each time, which sklearn.clone() rejects.
    cdef bytes ob
    cdef int binNo
    cdef int batch_size
    cdef int epochNo
    cdef double l
    cdef double g
    cdef list upper
    cdef list lower
    cdef double lr

    def __cinit__(self):
        # Runs before __init__ and before __setstate__/__reduce__ rebuilding,
        # so the pointer is always in a defined state for __dealloc__.
        self._thisptr = NULL

    def __init__(self, string ob, int binNo = 64, int batch_size = 200, int epochNo = 20, double l = 0.1, double g = 1.0, vector[double] upper = vector[double](), vector[double] lower = vector[double](), double lr = 1.0, max_depth = None, max_leaves = None):
        # __init__ can run again on a live object (set_params does this).
        if self._thisptr != NULL:
            del self._thisptr
            self._thisptr = NULL
        self._thisptr = new StochasticGradientTree(ob, binNo, batch_size, epochNo, l, g, upper, lower, lr,
            _limit("max_depth", max_depth), _limit("max_leaves", max_leaves))
        self._sync_params()

    def __dealloc__(self):
        # Was PyMem_Free on a pointer that came from C++ `new`: mismatched
        # allocator, and the destructor never ran, so the whole tree leaked.
        if self._thisptr != NULL:
            del self._thisptr
            self._thisptr = NULL

    cdef void _sync_params(self) except *:
        self.ob = self._thisptr.obType
        self.binNo = self._thisptr.bins
        self.batch_size = self._thisptr.batchSize
        self.epochNo = self._thisptr.epochs
        self.l = self._thisptr.mLambda
        self.g = self._thisptr.gamma
        self.upper = list(self._thisptr.upper_bounds)
        self.lower = list(self._thisptr.lower_bounds)
        self.lr = self._thisptr.learning_rate

    cdef void _load(self, bytes state) except *:
        if self._thisptr != NULL:
            del self._thisptr
            self._thisptr = NULL
        self._thisptr = new StochasticGradientTree()
        self._thisptr.deserialize(state)
        self._sync_params()

    def _params_from_state(self):
        """Constructor keyword values implied by the current C++ state."""
        objective = <bytes>self._thisptr.obType
        return {
            "objective": objective,
            "bins": self._thisptr.bins,
            "batch_size": self._thisptr.batchSize,
            "epochs": self._thisptr.epochs,
            "m_lambda": self._thisptr.mLambda,
            "gamma": self._thisptr.gamma,
            "upper_bounds": list(self._thisptr.upper_bounds),
            "lower_bounds": list(self._thisptr.lower_bounds),
            "lr": self._thisptr.learning_rate,
            "max_depth": self._thisptr.getMaxDepth() or None,
            "max_leaves": self._thisptr.getMaxLeaves() or None,
            "_estimator_type": "classifier" if objective == b"classification" else "regressor",
        }

    # ---- persistence ---------------------------------------------------

    def to_bytes(self):
        """Full model state: hyperparameters, bounds, tree topology and the
        per-leaf gradient/Hessian statistics. Reloading gives a model that
        continues training exactly where this one stopped."""
        if self._thisptr == NULL:
            raise ValueError("model is not initialised")
        return self._thisptr.serialize()

    @classmethod
    def from_bytes(cls, bytes state):
        return _sgt_rebuild(cls, state, None)

    def save(self, path):
        with open(path, "wb") as fh:
            fh.write(self.to_bytes())

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            return cls.from_bytes(fh.read())

    def __reduce__(self):
        # Replaces the old __getstate__/__setstate__ pair, which memcpy'd the
        # raw bytes of the C++ object. That copied pointers rather than the
        # data behind them, and `<bytes>(<char*>ptr)` truncated at the first
        # NUL byte, so the payload was empty in practice.
        if self._thisptr == NULL:
            raise ValueError("cannot pickle an uninitialised PyStochasticGradientTree")
        cdef bytes state = self._thisptr.serialize()
        attrs = getattr(self, "__dict__", None)
        return (_sgt_rebuild, (type(self), state, attrs))

    property thisptr:
        def __get__(self):
            return [(self._thisptr.obType, self._thisptr.bins,
                self._thisptr.batchSize, self._thisptr.epochs,
                self._thisptr.mLambda, self._thisptr.gamma,
                self._thisptr.upper_bounds, self._thisptr.lower_bounds,
                self._thisptr.learning_rate)]

    # ---- parameters ----------------------------------------------------

    def _require_untrained(self, name):
        # The tree copies these when it is created, so a later change would be
        # silently ignored.
        if self._thisptr.getFit():
            raise ValueError("cannot change %s on a trained tree" % name)

    def _sync_attr(self, name, value):
        # Keep the constructor-parameter attributes of the Python subclasses in
        # step, so that get_params, clone and set_params see the new value.
        attrs = getattr(self, "__dict__", None)
        if attrs is not None and name in attrs:
            attrs[name] = value

    def setEpochs(self, int d):
        self._thisptr.setEpochs(d)
        self.epochNo = d
        self._sync_attr("epochs", d)

    def getEpochs(self):
        return self._thisptr.getEpochs()

    def setBins(self, int b):
        self._require_untrained("bins")
        self._thisptr.setBins(b)
        self.binNo = b
        self._sync_attr("bins", b)

    def getBins(self):
        return self._thisptr.getBins()

    def setTrainBatchSize(self, int bs):
        self._require_untrained("batch_size")
        self._thisptr.setTrainBatchSize(bs)
        self.batch_size = bs
        self._sync_attr("batch_size", bs)

    def getTrainBatchSize(self):
        return self._thisptr.getTrainBatchSize()

    def setLambda(self, double l):
        self._require_untrained("m_lambda")
        self._thisptr.setLambda(l)
        self.l = l
        self._sync_attr("m_lambda", l)

    def getLambda(self):
        return self._thisptr.getLambda()

    def setGamma(self, double g):
        self._require_untrained("gamma")
        self._thisptr.setGamma(g)
        self.g = g
        self._sync_attr("gamma", g)

    def getGamma(self):
        return self._thisptr.getGamma()

    def get_depth(self):
        return self._thisptr.getDepth()

    def get_total_nodes(self):
        return self._thisptr.getTotalNodes()

    def set_learning_rate(self, double lr):
        self._thisptr.setLearningRate(lr)
        self.lr = lr
        self._sync_attr("lr", lr)

    def is_fit(self):
        return self._thisptr.getIsFit()

    # ---- fit / predict -------------------------------------------------

    def fit(self, X, y):
        if hasattr(X, "dtypes") and hasattr(X, "__array__"):
            X = X.to_numpy()

        isFit = self._thisptr.getFit()
        if isFit == 0:
            upper_bounds = np.max(X, axis=0).tolist()
            lower_bounds = np.min(X, axis=0).tolist()
            self._thisptr.setBounds(upper_bounds, lower_bounds)

        X = X.tolist()

        if 'pandas' in str(type(y)):
            y = y.to_numpy().tolist()

        self._thisptr.fit(X, y)
        self._sync_params()

    def predict_proba(self, X):
        if hasattr(X, "dtypes") and hasattr(X, "__array__"):
            X = X.to_numpy()

        isFit = self._thisptr.getFit()
        if isFit == 0:
            upper_bounds = np.max(X, axis=0).tolist()
            lower_bounds = np.min(X, axis=0).tolist()
            self._thisptr.setBounds(upper_bounds, lower_bounds)

        X = X.tolist()
        return np.array(self._thisptr.predictProba(X))

    def predict(self, X):
        y_pred = self.predict_proba(X)

        classifier = self._thisptr.getClassifierType()

        if classifier == 0:
            return [np.argmax(pred) for pred in y_pred]
        elif classifier == 1:
            return [np.max(pred) for pred in y_pred]

    # NOTE: __copy__ is deliberately gone. It used to return a *fresh, untrained*
    # tree built from the hyperparameters, so copy.copy() silently discarded the
    # model. copy/deepcopy now go through __reduce__ and produce a real copy.
