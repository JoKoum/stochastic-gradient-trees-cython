#include <vector>
#include <iostream>
#include <limits>
#include <algorithm>
#include <math.h>
#include "GradHess.hpp"
#include "GradHessStats.hpp"
#include "FeatureInfo.hpp"
#include "StreamingGradientTreeOptions.hpp"
#include "Split.hpp"
#include "Node.hpp"


Node::Node()
{
    mPrediction = 0.0;
    mDepth = 0;
    mInstances = 0;
    isSplit = false;
}

Node::Node(double prediction, int depth, const std::vector<bool> &hasSplit,
           const std::vector<FeatureInfo> &featureInfo, const StreamingGradientTreeOptions &options)
{
    mPrediction = prediction;
    mDepth = depth;
    mHasSplit = hasSplit;
    mFeatureInfo = featureInfo;
    mOptions = options;
    isSplit = false;
    reset();
}

void Node::reset()
{
    mUpdateStats = GradHessStats();
    mInstances = 0;
    releaseSplitStats();
}

void Node::releaseSplitStats()
{
    // clear() destroys the inner vectors but leaves the outer buffer allocated;
    // swapping with an empty vector actually returns the memory.
    std::vector<std::vector<GradHessStats>>().swap(mSplitStats);
}

void Node::releaseAllSplitStats()
{
    releaseSplitStats();
    for (std::size_t i = 0; i < mChildren.size(); i++)
    {
        mChildren[i].releaseAllSplitStats();
    }
}

Node* Node::getLeaf(const std::vector<int> &features)
{
    // Iterative rather than recursive: the old version took `features` by value,
    // so a depth-d tree copied the whole feature vector d times per lookup.
    Node *node = this;

    while (!node->mChildren.empty())
    {
        const FeatureType featureType = node->mFeatureInfo[node->mSplit.feature].type;
        const int value = features[node->mSplit.feature];
        Node *next = nullptr;

        if (value == -1)
        {
            next = &node->mChildren[0];
        }
        else if (featureType == FeatureType::nominal)
        {
            next = &node->mChildren[value];
        }
        else if (featureType == FeatureType::ordinal)
        {
            next = (value <= node->mSplit.index) ? &node->mChildren[0] : &node->mChildren[1];
        }
        else
        {
            std::cout << "Unhandled attribute type" << std::endl;
            return node;
        }

        node = next;
    }

    return node;
}

void Node::update(const std::vector<int> &features, const GradHess &gradHess, int maxChildren)
{
    mInstances++;
    mUpdateStats.addObservation(gradHess);

    if (maxChildren < 2)
    {
        return;
    }
    if (mSplitStats.empty())
    {
        mSplitStats.resize(mFeatureInfo.size());
    }
    for (std::size_t i = 0; i < features.size(); i++)
    {
        if (features[i] == -1)
        {
            continue;
        }
        std::vector<GradHessStats> &bins = mSplitStats[i];
        std::vector<GradHessStats>::iterator it = std::lower_bound(
            bins.begin(), bins.end(), features[i],
            [](const GradHessStats &b, int bin) { return b.bin < bin; });
        if (it == bins.end() || it->bin != features[i])
        {
            const std::size_t pos = it - bins.begin();
            if (bins.size() == bins.capacity())
            {
                // Grow in small steps, never past the number of bins: the
                // default doubling would waste up to half of the block.
                bins.reserve(std::min<std::size_t>(mFeatureInfo[i].categories, bins.size() + 4));
            }
            GradHessStats fresh;
            fresh.bin = features[i];
            it = bins.insert(bins.begin() + pos, fresh);
        }
        it->addObservation(gradHess);
    }
}

std::vector<GradHessStats> Node::denseStats(std::size_t feature) const
{
    std::vector<GradHessStats> dense(mFeatureInfo[feature].categories);
    for (const GradHessStats &b : mSplitStats[feature])
    {
        dense[b.bin] = b;
    }
    return dense;
}

double Node::predict() const
{
    return mPrediction;
}

bool Node::checkIfSplit() const
{
    return isSplit;
}

Split Node::findBestSplit(int maxChildren)
{
    Split best = Split();
    // We can try to update the prediction using the new gradient information
    best.deltaPredictions = std::vector<double>{computeDeltaPrediction(mUpdateStats.getMean())};
    best.lossMean = mUpdateStats.getDeltaLossMean(best.deltaPredictions[0]);
    best.lossVariance = mUpdateStats.getDeltaLossVariance(best.deltaPredictions[0]);
    best.feature = -1;
    best.index = -1;
    for (std::size_t i = 0; i < mSplitStats.size(); i++)
    {
        Split candidate = Split();
        candidate.feature = (int)i;
        std::vector<GradHessStats> stats = denseStats(i);

        if (mFeatureInfo[i].type == FeatureType::nominal)
        {
            if (mHasSplit[i] || mFeatureInfo[i].categories > maxChildren)
            {
                continue;
            }
            candidate.deltaPredictions = std::vector<double>(stats.size());
            double lossMean = 0.0;
            double lossVar = 0.0;
            int observations = 0;

            for (std::size_t j = 0; j < stats.size(); j++)
            {
                double p = computeDeltaPrediction(stats[j].getMean());
                double m = stats[j].getDeltaLossMean(p);
                double s = stats[j].getDeltaLossVariance(p);
                int n = stats[j].getObservationCount();
                candidate.deltaPredictions[j] = p;
                lossMean = GradHessStats::combineMean(lossMean, observations, m, n);
                lossVar = GradHessStats::combineVariance(lossMean, lossVar, observations, m, s, n);
                observations += n;
            }
            candidate.lossMean = lossMean + stats.size() * mOptions.gamma / mInstances;
            candidate.lossVariance = lossVar;
        }
        else if (mFeatureInfo[i].type == FeatureType::ordinal)
        {
            std::vector<GradHessStats> forwardCumulativeSum(mFeatureInfo[i].categories - 1);
            std::vector<GradHessStats> backwardCumulativeSum(mFeatureInfo[i].categories - 1);
            // Compute the split stats for each possible split point
            for (int j = 0; j < mFeatureInfo[i].categories - 1; j++)
            {
                forwardCumulativeSum[j] = GradHessStats();
                forwardCumulativeSum[j].add(stats[j]);
                if (j > 0)
                {
                    forwardCumulativeSum[j].add(forwardCumulativeSum[j - 1]);
                }
            }
            for (int j = mFeatureInfo[i].categories - 2; j >= 0; j--)
            {
                backwardCumulativeSum[j] = GradHessStats();
                backwardCumulativeSum[j].add(stats[j + 1]);
                if ((std::size_t)(j + 1) < backwardCumulativeSum.size())
                {
                    backwardCumulativeSum[j].add(backwardCumulativeSum[j + 1]);
                }
            }
            candidate.lossMean = std::numeric_limits<double>::infinity();
            candidate.deltaPredictions = std::vector<double>(2);
            for (std::size_t j = 0; j < forwardCumulativeSum.size(); j++)
            {
                double deltaPredLeft = computeDeltaPrediction(forwardCumulativeSum[j].getMean());
                double lossMeanLeft = forwardCumulativeSum[j].getDeltaLossMean(deltaPredLeft);
                double lossVarLeft = forwardCumulativeSum[j].getDeltaLossVariance(deltaPredLeft);
                int numLeft = forwardCumulativeSum[j].getObservationCount();
                double deltaPredRight = computeDeltaPrediction(backwardCumulativeSum[j].getMean());
                double lossMeanRight = backwardCumulativeSum[j].getDeltaLossMean(deltaPredRight);
                double lossVarRight = backwardCumulativeSum[j].getDeltaLossVariance(deltaPredRight);
                int numRight = backwardCumulativeSum[j].getObservationCount();
                double lossMean = GradHessStats::combineMean(lossMeanLeft, numLeft, lossMeanRight, numRight);
                double lossVar = GradHessStats::combineVariance(lossMeanLeft, lossVarLeft, numLeft, lossMeanRight, lossVarRight, numRight);

                if (lossMean < candidate.lossMean)
                {
                    candidate.lossMean = lossMean + 2.0 * mOptions.gamma / mInstances;
                    candidate.lossVariance = lossVar;
                    candidate.index = (int)j;
                    candidate.deltaPredictions[0] = deltaPredLeft;
                    candidate.deltaPredictions[1] = deltaPredRight;
                }
            }
        }
        else
        {
            std::cout << "Unhandled attribute type" << std::endl;
        }
        if (candidate.lossMean < best.lossMean)
        {
            best = candidate;
        }
    }
    return best;
}

void Node::applySplit(const Split &split)
{
    // Should we just update the prediction being made?
    if (split.feature == -1)
    {
        mPrediction += split.deltaPredictions[0];
        isSplit = false;
        reset();
        return;
    }

    mSplit = split;
    mHasSplit[split.feature] = true;

    if (mFeatureInfo[split.feature].type == FeatureType::nominal)
    {
        // Was `for (i = 0; i < mChildren.size(); i++)`, which never executed
        // because mChildren is empty here: no children were ever created and
        // StreamingGradientTree::update then indexed mChildren[0].
        const int categories = mFeatureInfo[split.feature].categories;
        mChildren.reserve(categories);
        for (int i = 0; i < categories; i++)
        {
            mChildren.emplace_back(mPrediction + split.deltaPredictions[i], mDepth + 1,
                                   mHasSplit, mFeatureInfo, mOptions);
        }
    }
    else if (mFeatureInfo[split.feature].type == FeatureType::ordinal)
    {
        // reserve() first: without it the second push_back reallocates and
        // copies the first child, split stats and all.
        mChildren.reserve(2);
        mChildren.emplace_back(mPrediction + split.deltaPredictions[0], mDepth + 1,
                               mHasSplit, mFeatureInfo, mOptions);
        mChildren.emplace_back(mPrediction + split.deltaPredictions[1], mDepth + 1,
                               mHasSplit, mFeatureInfo, mOptions);
    }
    else
    {
        std::cout << "Unhandled attribute type" << std::endl;
        return;
    }

    isSplit = true;
    // Free up memory used by the split stats
    releaseSplitStats();
}

double Node::computeDeltaPrediction(const GradHess &gradHess) const
{
    return -gradHess.gradient / (gradHess.hessian + 2.2250738585072014E-308 + mOptions.lambda);
}

void Node::serialize(std::ostream &os) const
{
    os << mPrediction << ' ' << mDepth << ' ' << mInstances << ' ' << (isSplit ? 1 : 0) << '\n';

    os << mSplit.feature << ' ' << mSplit.index << ' '
       << mSplit.lossMean << ' ' << mSplit.lossVariance << ' '
       << mSplit.deltaPredictions.size();
    for (std::size_t i = 0; i < mSplit.deltaPredictions.size(); i++)
    {
        os << ' ' << mSplit.deltaPredictions[i];
    }
    os << '\n';

    os << mHasSplit.size();
    for (std::size_t i = 0; i < mHasSplit.size(); i++)
    {
        os << ' ' << (mHasSplit[i] ? 1 : 0);
    }
    os << '\n';

    mUpdateStats.serialize(os);
    os << '\n';

    os << mSplitStats.size() << '\n';
    for (std::size_t i = 0; i < mSplitStats.size(); i++)
    {
        os << mSplitStats[i].size();
        for (std::size_t j = 0; j < mSplitStats[i].size(); j++)
        {
            os << ' ' << mSplitStats[i][j].bin << ' ';
            mSplitStats[i][j].serialize(os);
        }
        os << '\n';
    }

    os << mChildren.size() << '\n';
    for (std::size_t i = 0; i < mChildren.size(); i++)
    {
        mChildren[i].serialize(os);
    }
}

void Node::deserialize(std::istream &is, const std::vector<FeatureInfo> &featureInfo,
                       const StreamingGradientTreeOptions &options)
{
    mFeatureInfo = featureInfo;
    mOptions = options;

    int splitFlag = 0;
    mPrediction = cysgt::readDouble(is);
    is >> mDepth >> mInstances >> splitFlag;
    isSplit = (splitFlag != 0);

    std::size_t n = 0;
    is >> mSplit.feature >> mSplit.index;
    mSplit.lossMean = cysgt::readDouble(is);
    mSplit.lossVariance = cysgt::readDouble(is);
    is >> n;
    mSplit.deltaPredictions.assign(n, 0.0);
    for (std::size_t i = 0; i < n; i++)
    {
        mSplit.deltaPredictions[i] = cysgt::readDouble(is);
    }

    is >> n;
    mHasSplit.assign(n, false);
    for (std::size_t i = 0; i < n; i++)
    {
        int b = 0;
        is >> b;
        mHasSplit[i] = (b != 0);
    }

    mUpdateStats.deserialize(is);

    is >> n;
    mSplitStats.assign(n, std::vector<GradHessStats>());
    for (std::size_t i = 0; i < n; i++)
    {
        std::size_t m = 0;
        is >> m;
        mSplitStats[i].assign(m, GradHessStats());
        for (std::size_t j = 0; j < m; j++)
        {
            is >> mSplitStats[i][j].bin;
            mSplitStats[i][j].deserialize(is);
        }
    }

    is >> n;
    mChildren.clear();
    mChildren.reserve(n);
    for (std::size_t i = 0; i < n; i++)
    {
        mChildren.emplace_back();
        mChildren.back().deserialize(is, featureInfo, options);
    }
}
