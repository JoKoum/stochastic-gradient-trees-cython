#include <vector>
#include <iostream>
#include <algorithm>
#include <limits>
#include <math.h>
#include "GradHess.hpp"
#include "GradHessStats.hpp"
#include "FeatureInfo.hpp"
#include "StreamingGradientTreeOptions.hpp"
#include "Statistics.cpp"
#include "Split.hpp"
#include "StreamingGradientTree.hpp"
#include "Node.cpp"

StreamingGradientTree::StreamingGradientTree(const std::vector<FeatureInfo> &featureInfo,
                                             const StreamingGradientTreeOptions &options)
{
    mFeatureInfo = featureInfo;
    mOptions = options;

    std::vector<bool> hasSplit(mFeatureInfo.size(), false);

    // The root is a node, so the count starts at 1. It previously started at 0,
    // which made getTotalNodes() report one fewer node than the tree contains.
    mNumNodes = 1;
    mNumNodeUpdates = 0;
    mMaxDepth = 1;
    mNumSplits = 0;
    mRoot = new Node(options.initialPrediction, 1, hasSplit, mFeatureInfo, mOptions);
}

StreamingGradientTree::~StreamingGradientTree()
{
    delete mRoot;
    mRoot = nullptr;
}

int StreamingGradientTree::getNumNodes()
{
    return mNumNodes;
}

int StreamingGradientTree::getNumNodeUpdates()
{
    return mNumNodeUpdates;
}

int StreamingGradientTree::getNumSplits()
{
    return mNumSplits;
}

int StreamingGradientTree::getNumLeaves() const
{
    // Every split turns exactly one leaf into an internal node.
    return mNumNodes - mNumSplits;
}

int StreamingGradientTree::maxChildren(const Node &leaf) const
{
    if (mOptions.maxDepth > 0 && leaf.mDepth >= mOptions.maxDepth)
    {
        return 0;
    }
    if (mOptions.maxLeaves > 0)
    {
        // Splitting replaces this leaf, so its own slot is reusable.
        return mOptions.maxLeaves - getNumLeaves() + 1;
    }
    return std::numeric_limits<int>::max();
}

int StreamingGradientTree::getDepth()
{
    return mMaxDepth;
}

void StreamingGradientTree::update(const std::vector<int> &features, const GradHess &gradHess)
{
    Node *leaf = mRoot->getLeaf(features);
    const int allowed = maxChildren(*leaf);
    leaf->update(features, gradHess, allowed);
    mNumNodeUpdates++;

    if (leaf->mInstances % mOptions.gracePeriod != 0)
    {
        return;
    }

    Split bestSplit = leaf->findBestSplit(allowed);

    double p = computePValue(bestSplit, leaf->mInstances);

    if (p < mOptions.delta && bestSplit.lossMean < 0.0)
    {
        leaf->applySplit(bestSplit);
        if (leaf->checkIfSplit())
        {
            mNumNodes += (int)leaf->mChildren.size();
            mNumSplits++;
            mMaxDepth = std::max(mMaxDepth, leaf->mChildren[0].mDepth);

            if (mOptions.maxLeaves > 0 && getNumLeaves() >= mOptions.maxLeaves)
            {
                // No leaf can split any more; drop what the others collected.
                mRoot->releaseAllSplitStats();
            }
        }
    }
}

double StreamingGradientTree::predict(const std::vector<int> &features)
{
    return mRoot->getLeaf(features)->predict();
}

double StreamingGradientTree::computePValue(const Split &split, int instances)
{
    // H0: the expected loss is zero
    // HA: the expected loss is not zero
    try
    {
        double F = instances * pow(split.lossMean, 2.0) / split.lossVariance;
        return Statistics::FProbability(F, 1, instances - 1);
    }
    catch (const std::logic_error &e)
    {
        return 1.0;
    }
}

void StreamingGradientTree::serialize(std::ostream &os) const
{
    os << mFeatureInfo.size();
    for (std::size_t i = 0; i < mFeatureInfo.size(); i++)
    {
        os << ' ' << (int)mFeatureInfo[i].type << ' ' << mFeatureInfo[i].categories;
    }
    os << '\n';

    os << mOptions.delta << ' ' << mOptions.gracePeriod << ' '
       << mOptions.initialPrediction << ' ' << mOptions.lambda << ' ' << mOptions.gamma << ' '
       << mOptions.maxDepth << ' ' << mOptions.maxLeaves << '\n';

    os << mNumNodes << ' ' << mNumNodeUpdates << ' ' << mMaxDepth << ' ' << mNumSplits << '\n';

    mRoot->serialize(os);
}

StreamingGradientTree* StreamingGradientTree::deserialize(std::istream &is)
{
    std::vector<FeatureInfo> featureInfo;
    StreamingGradientTreeOptions options;

    std::size_t n = 0;
    is >> n;
    featureInfo.resize(n);
    for (std::size_t i = 0; i < n; i++)
    {
        int t = 0;
        is >> t >> featureInfo[i].categories;
        featureInfo[i].type = (FeatureType)t;
    }

    options.delta = cysgt::readDouble(is);
    is >> options.gracePeriod;
    options.initialPrediction = cysgt::readDouble(is);
    options.lambda = cysgt::readDouble(is);
    options.gamma = cysgt::readDouble(is);
    is >> options.maxDepth >> options.maxLeaves;

    StreamingGradientTree *tree = new StreamingGradientTree(featureInfo, options);
    is >> tree->mNumNodes >> tree->mNumNodeUpdates >> tree->mMaxDepth >> tree->mNumSplits;
    tree->mRoot->deserialize(is, featureInfo, options);

    return tree;
}
