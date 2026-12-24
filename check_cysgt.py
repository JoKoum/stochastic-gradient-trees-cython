"""End-to-end check of the compiled cysgt package. Run after `pip install`:

    python check_cysgt.py
"""
import copy
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split

from cysgt.StochasticGradientTree import StochasticGradientTreeClassifier as SGT
from cysgt.StochasticGradientTree import StochasticGradientTreeRegressor
from cysgt.utils.OneVsRestClassifier import OneVsRestClassifier

# Loads the pickle in a brand new process, predicts, trains further, predicts.
CHILD = """
import pickle, sys, numpy as np
d = pickle.load(open(sys.argv[1], 'rb'))
t = d['tree']
before = t.predict_proba(d['Xte'])
t.fit(d['Xtr'], d['ytr'])
np.savez(sys.argv[2], before=before, after=t.predict_proba(d['Xte']), nodes=t.get_total_nodes())
"""

failures = []


def check(name, ok, info=""):
    print("%-4s %s %s" % ("ok" if ok else "FAIL", name, info))
    if not ok:
        failures.append(name)


def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.34, random_state=0)

    tree = SGT()
    tree.fit(Xtr, ytr)
    acc = float(np.mean(np.array(tree.predict(Xte)) == yte.to_numpy()))
    check("breast cancer accuracy > 0.8", acc > 0.8, "(%.3f)" % acc)
    check("tree has split", tree.get_total_nodes() > 1, "(%d nodes)" % tree.get_total_nodes())

    # Pickle, reload in a new process, continue training there and here.
    p0 = tree.predict_proba(Xte)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "m.pkl"), os.path.join(tmp, "r.npz")
        with open(src, "wb") as fh:
            pickle.dump({"tree": tree, "Xtr": Xtr, "ytr": ytr, "Xte": Xte}, fh)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p or os.getcwd() for p in sys.path))
        subprocess.run([sys.executable, "-c", CHILD, src, dst], check=True, env=env)
        with np.load(dst) as r:
            before, after, nodes = r["before"], r["after"], int(r["nodes"])

    dup = copy.deepcopy(tree)
    tree.fit(Xtr, ytr)
    check("reloaded in new process: same predictions", np.array_equal(p0, before))
    check("resumed training matches uninterrupted",
          np.array_equal(tree.predict_proba(Xte), after) and nodes == tree.get_total_nodes(),
          "(%d nodes)" % nodes)
    check("deepcopy is independent", np.array_equal(dup.predict_proba(Xte), p0))

    c = clone(SGT(batch_size=1000, bins=300))
    check("sklearn clone keeps params", (c.batch_size, c.bins) == (1000, 300))
    check("sklearn clone is untrained", not clone(tree).is_fit())

    for params, expected in (({"max_depth": 1}, 1), ({"max_depth": 2}, 2), ({"max_leaves": 3}, 3)):
        t = clone(SGT(**params))
        t.fit(Xtr, ytr)
        r = pickle.loads(pickle.dumps(t))
        t.fit(Xtr, ytr)
        r.fit(Xtr, ytr)
        leaves = (t.get_total_nodes() + 1) // 2  # every split is binary
        check("limit %s holds, also after pickling" % params,
              leaves == expected and t.get_depth() <= params.get("max_depth", expected)
              and np.array_equal(t.predict_proba(Xte), r.predict_proba(Xte)),
              "(%d leaves, depth %d)" % (leaves, t.get_depth()))

    # set_params must reach the C++ model: same result as the constructor, and
    # different from the defaults.
    default = SGT()
    default.fit(Xtr, ytr)
    p_default = default.predict_proba(Xte)
    for params in ({"bins": 8}, {"batch_size": 50}, {"epochs": 2}, {"m_lambda": 50.0}, {"gamma": 40.0},
                   {"max_depth": 2}, {"max_leaves": 2}):
        a, b = SGT(**params), SGT().set_params(**params)
        a.fit(Xtr, ytr)
        b.fit(Xtr, ytr)
        pa = a.predict_proba(Xte)
        check("set_params %s takes effect" % params,
              np.array_equal(pa, b.predict_proba(Xte)) and not np.array_equal(pa, p_default))

    for setter, name, value in (("setBins", "bins", 8), ("setTrainBatchSize", "batch_size", 50),
                                ("setEpochs", "epochs", 2), ("setLambda", "m_lambda", 50.0),
                                ("setGamma", "gamma", 40.0)):
        a, b = SGT(**{name: value}), SGT()
        getattr(b, setter)(value)
        c = clone(b).set_params(max_depth=None)  # must not undo the setter
        for t in (a, b, c):
            t.fit(Xtr, ytr)
        pa = a.predict_proba(Xte)
        check("%s takes effect, also after clone" % setter,
              np.array_equal(pa, b.predict_proba(Xte)) and np.array_equal(pa, c.predict_proba(Xte))
              and not np.array_equal(pa, p_default))
        if name != "epochs":
            try:
                getattr(default, setter)(value)
                refused = False
            except ValueError:
                refused = getattr(default, name) != value
            check("%s on trained tree is refused" % setter, refused)

    a, b = SGT(), SGT()
    a.set_learning_rate(0.3)
    b.set_learning_rate(0.3)
    b.set_params(bins=64)
    a.fit(Xtr, ytr)
    b.fit(Xtr, ytr)
    check("set_params keeps the learning rate",
          np.array_equal(a.predict_proba(Xte), b.predict_proba(Xte))
          and not np.array_equal(a.predict_proba(Xte), p_default))

    r = StochasticGradientTreeRegressor().set_params(bins=8)
    check("set_params on regressor", r.getBins() == 8 and r.thisptr[0][0] == b"regression")

    try:
        default.set_params(bins=8)
        check("set_params on trained tree is refused", False)
    except ValueError:
        check("set_params on trained tree is refused",
              default.bins == 64 and np.array_equal(default.predict_proba(Xte), p_default))
    default.set_params(epochs=3)
    check("epochs can change on a trained tree", default.getEpochs() == 3 and default.is_fit())

    grid = [1, 2, None]
    gs = GridSearchCV(SGT(), {"max_depth": grid}, scoring="accuracy", cv=3, error_score="raise").fit(X, y)
    got = gs.cv_results_["mean_test_score"]
    want = [cross_val_score(SGT(max_depth=d), X, y, scoring="accuracy", cv=3).mean() for d in grid]
    check("grid search scores the requested settings",
          np.allclose(got, want) and len(set(got)) > 1, "(%s)" % np.round(got, 3))

    iris = load_iris(as_frame=True)
    Xtr, Xte, ytr, yte = train_test_split(iris.data, iris.target, test_size=0.34, random_state=0)
    ovr = OneVsRestClassifier(SGT())
    ovr.fit(Xtr, ytr)
    acc = float(np.mean(ovr.predict(Xte) == yte.to_numpy()))
    check("iris one-vs-rest accuracy > 0.6", acc > 0.6, "(%.3f)" % acc)

    print("\n%s" % ("FAILED: " + ", ".join(failures) if failures else "ALL CHECKS PASSED"))
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
