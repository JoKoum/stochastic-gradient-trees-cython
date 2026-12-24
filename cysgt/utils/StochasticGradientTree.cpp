#include "StreamingGradientTree.cpp"
#include "StreamingGradientTreeOptions.hpp"
#include "FeatureInfo.hpp"
#include "FeatureType.hpp"
#include "SquaredError.hpp"
#include "SoftmaxCrossEntropy.hpp"
#include "StochasticGradientTree.hpp"
#include "Serialization.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>

static const char *CYSGT_STATE_MAGIC = "CYSGT";
static const int   CYSGT_STATE_VERSION = 2;

StochasticGradientTree::StochasticGradientTree()
{
    tree = nullptr;
    bins = 64;
    batchSize = 200;
    epochs = 20;
    mLambda = 0.1;
    gamma = 1.0;
    learning_rate = 1.0;
    obType = "classification";
    MinMaxProvided = false;
    isFit = false;
    samplesSeen = 0;
    options = StreamingGradientTreeOptions();
}


StochasticGradientTree::StochasticGradientTree(std::string ob, int binNo = 64, int batch_size = 200, int epochNo = 20, double l = 0.1, double g = 1.0, std::vector<double> upper = {}, std::vector<double> lower = {}, double lr = 1.0, int maxDepth = 0, int maxLeaves = 0)
{
    tree = nullptr;
    bins = binNo;
    batchSize = batch_size;
    epochs = epochNo;
    mLambda = l;
    gamma = g;
    lower_bounds = lower;
    upper_bounds = upper;
    learning_rate = lr;
    obType = ob;

    if (obType == "classification")
    {
        softmaxObjective = SoftmaxCrossEntropy();
    }
    else if (obType == "regression")
    {
        squaredObjective = SquaredError();
    }

    options = StreamingGradientTreeOptions();
    options.gracePeriod = batch_size;
    options.lambda = mLambda;
    options.gamma = gamma;
    options.maxDepth = maxDepth;
    options.maxLeaves = maxLeaves;

    MinMaxProvided = !(upper_bounds.empty() && lower_bounds.empty());

    isFit = false;

    samplesSeen = 0;
}

StochasticGradientTree::~StochasticGradientTree()
{
    // Without this the whole node structure was leaked on every discarded
    // estimator: nothing ever called ~StreamingGradientTree().
    delete tree;
    tree = nullptr;
}

int StochasticGradientTree::getEpochs()
{
    return epochs;
}

void StochasticGradientTree::setEpochs(int ep)
{
    epochs = ep;
}
        
int StochasticGradientTree::getBins()
{
    return bins;
}

void StochasticGradientTree::setBins(int b)
{
    bins = b;
}

void StochasticGradientTree::setFit(bool fit)
{
    isFit = fit;
}

bool StochasticGradientTree::getFit()
{
    return isFit;
}

void StochasticGradientTree::setTrainBatchSize(int bs)
{
    batchSize = bs;
    options.gracePeriod = bs;
}

int StochasticGradientTree::getTrainBatchSize()
{
    return batchSize;
}

void StochasticGradientTree::setLambda(double l)
{
    mLambda = l;
    options.lambda = l;
}
        
double StochasticGradientTree::getLambda()
{
    return mLambda;
}

void StochasticGradientTree::setGamma(double g)
{
    gamma = g;
    options.gamma = g;
}

double StochasticGradientTree::getGamma()
{
    return gamma;
}

int StochasticGradientTree::getDepth()
{
    if (!isFit || tree == nullptr)
    {
        return 0;
    }
    return tree->getDepth();
}

int StochasticGradientTree::getTotalNodes()
{
    if (!isFit || tree == nullptr)
    {
        return 0;
    }
    return tree->getNumNodes();
}

int StochasticGradientTree::getMaxDepth()
{
    return options.maxDepth;
}

int StochasticGradientTree::getMaxLeaves()
{
    return options.maxLeaves;
}

void StochasticGradientTree::setLearningRate(double lr)
{
    learning_rate = lr;
}

double StochasticGradientTree::getLearningRate()
{
    return learning_rate;
}

void StochasticGradientTree::setBounds(const std::vector<double> &u, const std::vector<double> &l)
{
    upper_bounds = u;
    lower_bounds = l;
}

int StochasticGradientTree::getIsFit()
{
    return isFit;
}

int StochasticGradientTree::getClassifierType()
{
    int result = -1;

    if (obType == "classification")
    {
        result = 0;
    }
    else if (obType == "regression")
    {
        result = 1;
    }
    
    return result;
}

std::vector<std::vector<int>> StochasticGradientTree::createFeatures(const std::vector<std::vector<double>> &X,
                                                                     const std::vector<double> &u,
                                                                     const std::vector<double> &l)
{
    // The old version copied up to the first 1000+ rows into a `samples` member
    // that nothing ever read. Removed.
    samplesSeen += X.size();

    if (!MinMaxProvided)
    {
        upper_bounds = u;
        lower_bounds = l;
    }

    if (!isFit)
    {
        fInfo = FeatureInfo();
        fInfo.setFeatureType(FeatureType::ordinal);
        fInfo.setCategories(bins);

        featureInfo.clear();
        buckets.clear();
        featureInfo.reserve(X[0].size());
        buckets.reserve(X[0].size());

        for (std::size_t i = 0; i < X[0].size(); i++)
        {
            featureInfo.push_back(fInfo);
            buckets.push_back(bins);
        }
    }

    std::vector<std::vector<int>> discretized(X.size());

    for (std::size_t i = 0; i < X.size(); i++)
    {
        discretized[i] = discretize(X[i]);
    }

    return discretized;
}

std::vector<int> StochasticGradientTree::discretize(const std::vector<double> &observations)
{
    std::vector<int> discretized;
    discretized.reserve(observations.size());
    double scaling;

    for (std::size_t i = 0; i < observations.size(); i++)
    {
        if (upper_bounds[i] == lower_bounds[i])
        {
            scaling = 1;
        }
        else
        {
            scaling = (observations[i] - lower_bounds[i]) / (upper_bounds[i] - lower_bounds[i]);
        }

        // Was a data member (`scaled_observations`), which made discretize()
        // stateful and non-reentrant for no reason.
        int scaled = (int)(buckets[i] * scaling);
        scaled = std::min(buckets[i] - 1, std::max(0, scaled));
        discretized.push_back(scaled);
    }

    return discretized;
}

void StochasticGradientTree::train(const std::vector<int> &x, double y)
{
    double pred = tree->predict(x);

    std::vector<double> prediction = {pred};
    std::vector<double> groundTruth = {y};

    std::vector<GradHess> gradHess;

    if (obType == "classification")
    {
        gradHess = softmaxObjective.computeDerivatives(groundTruth, prediction);
    }
    else if (obType == "regression")
    {
        gradHess = squaredObjective.computeDerivatives(groundTruth, prediction);
    }

    GradHess gh = GradHess(gradHess[0].gradient * learning_rate, gradHess[0].hessian * learning_rate);
    tree->update(x, gh);
}

void StochasticGradientTree::fit(const std::vector<std::vector<double>> &X, const std::vector<double> &y)
{
    std::vector<std::vector<int>> features = createFeatures(X, upper_bounds, lower_bounds);

    if (tree == nullptr)
    {
        tree = new StreamingGradientTree(featureInfo, options);
    }

    for (int e = 1; e < epochs + 1; e++)
    {
        for (std::size_t i = 0; i < features.size(); i++)
        {
            train(features[i], y[i]);
        }
    }
    isFit = true;
}

std::vector<std::vector<double>> StochasticGradientTree::predictProba(const std::vector<std::vector<double>> &X)
{
    std::vector<std::vector<int>> features = createFeatures(X, upper_bounds, lower_bounds);

    std::vector<double> logits(X.size());
    std::vector<std::vector<double>> probs(X.size()), proba(X.size());

    if (!isFit || tree == nullptr)
    {
        for (std::size_t i = 0; i < X.size(); i++)
        {
            proba[i] = {0, 0};
        }
        return proba;
    }

    for (std::size_t i = 0; i < features.size(); i++)
    {
        logits[i] = tree->predict(features[i]);
    }

    if (obType == "classification")
    {
        for (std::size_t i = 0; i < logits.size(); i++)
        {
            probs[i] = softmaxObjective.transfer({logits[i]});
        }

        for (std::size_t i = 0; i < probs.size(); i++)
        {
            proba[i] = {probs[i][1], probs[i][0]};
        }
    }
    else if (obType == "regression")
    {
        for (std::size_t i = 0; i < logits.size(); i++)
        {
            proba[i] = {logits[i], logits[i]};
        }
    }

    return proba;
}

std::string StochasticGradientTree::serialize() const
{
    std::ostringstream os;
    // 17 significant digits round-trips an IEEE-754 double exactly.
    os << std::setprecision(17);

    os << CYSGT_STATE_MAGIC << ' ' << CYSGT_STATE_VERSION << '\n';
    os << obType << '\n';
    os << bins << ' ' << batchSize << ' ' << epochs << '\n';
    os << mLambda << ' ' << gamma << ' ' << learning_rate << '\n';
    os << (MinMaxProvided ? 1 : 0) << ' ' << (isFit ? 1 : 0) << ' ' << samplesSeen << '\n';
    os << options.delta << ' ' << options.gracePeriod << ' ' << options.initialPrediction << ' '
       << options.lambda << ' ' << options.gamma << ' '
       << options.maxDepth << ' ' << options.maxLeaves << '\n';

    os << upper_bounds.size();
    for (std::size_t i = 0; i < upper_bounds.size(); i++) os << ' ' << upper_bounds[i];
    os << '\n';

    os << lower_bounds.size();
    for (std::size_t i = 0; i < lower_bounds.size(); i++) os << ' ' << lower_bounds[i];
    os << '\n';

    os << featureInfo.size();
    for (std::size_t i = 0; i < featureInfo.size(); i++)
        os << ' ' << (int)featureInfo[i].type << ' ' << featureInfo[i].categories;
    os << '\n';

    os << buckets.size();
    for (std::size_t i = 0; i < buckets.size(); i++) os << ' ' << buckets[i];
    os << '\n';

    os << (int)fInfo.type << ' ' << fInfo.categories << '\n';

    os << (tree != nullptr ? 1 : 0) << '\n';
    if (tree != nullptr)
    {
        tree->serialize(os);
    }

    return os.str();
}

void StochasticGradientTree::deserialize(const std::string &state)
{
    std::istringstream is(state);

    std::string magic;
    int version = 0;
    is >> magic >> version;

    if (magic != CYSGT_STATE_MAGIC)
    {
        throw std::runtime_error("cysgt: not a serialised StochasticGradientTree");
    }
    if (version != CYSGT_STATE_VERSION)
    {
        throw std::runtime_error("cysgt: unsupported state version");
    }

    delete tree;
    tree = nullptr;

    int minMaxFlag = 0, fitFlag = 0, hasTree = 0, t = 0;
    unsigned long long seen = 0;
    std::size_t n = 0;

    is >> obType;
    is >> bins >> batchSize >> epochs;
    mLambda = cysgt::readDouble(is);
    gamma = cysgt::readDouble(is);
    learning_rate = cysgt::readDouble(is);
    is >> minMaxFlag >> fitFlag >> seen;
    MinMaxProvided = (minMaxFlag != 0);
    isFit = (fitFlag != 0);
    samplesSeen = (size_t)seen;

    options.delta = cysgt::readDouble(is);
    is >> options.gracePeriod;
    options.initialPrediction = cysgt::readDouble(is);
    options.lambda = cysgt::readDouble(is);
    options.gamma = cysgt::readDouble(is);
    is >> options.maxDepth >> options.maxLeaves;

    is >> n;
    upper_bounds.assign(n, 0.0);
    for (std::size_t i = 0; i < n; i++) upper_bounds[i] = cysgt::readDouble(is);

    is >> n;
    lower_bounds.assign(n, 0.0);
    for (std::size_t i = 0; i < n; i++) lower_bounds[i] = cysgt::readDouble(is);

    is >> n;
    featureInfo.assign(n, FeatureInfo());
    for (std::size_t i = 0; i < n; i++)
    {
        is >> t >> featureInfo[i].categories;
        featureInfo[i].type = (FeatureType)t;
    }

    is >> n;
    buckets.assign(n, 0);
    for (std::size_t i = 0; i < n; i++) is >> buckets[i];

    is >> t >> fInfo.categories;
    fInfo.type = (FeatureType)t;

    is >> hasTree;
    if (hasTree)
    {
        tree = StreamingGradientTree::deserialize(is);
    }

    if (is.fail())
    {
        delete tree;
        tree = nullptr;
        throw std::runtime_error("cysgt: truncated or corrupt state");
    }
}
