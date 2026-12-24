#ifndef SGTNODE
#define SGTNODE
#include <vector>
#include <istream>
#include <ostream>
#include <math.h>
#include "GradHess.hpp"
#include "GradHessStats.hpp"
#include "FeatureInfo.hpp"
#include "StreamingGradientTreeOptions.hpp"
#include "Split.hpp"
#include "Serialization.hpp"

class Node
{
    public:
    double mPrediction;
    std::vector<Node> mChildren;
    Split mSplit;
    GradHessStats mUpdateStats;
    // Per feature, the bins that have received data, sorted by bin. Most leaves
    // only ever see a few of the bins, so storing all of them (features x bins
    // x 48 bytes per leaf) dominated the memory of a growing tree. Empty until
    // the first update, and always empty for leaves that may not split.
    std::vector<std::vector<GradHessStats>> mSplitStats;
    std::vector<FeatureInfo> mFeatureInfo;
    StreamingGradientTreeOptions mOptions;
    int mDepth;
    std::vector<bool> mHasSplit;
    int mInstances;
    bool isSplit;

    Node();
    Node(double prediction, int depth, const std::vector<bool> &hasSplit,
         const std::vector<FeatureInfo> &featureInfo, const StreamingGradientTreeOptions &options);

    // NOTE: deliberately no user-declared destructor. Declaring one suppresses
    // the implicit move constructor, which made every push_back on mChildren
    // deep-copy the ~(features x bins) mSplitStats block of each existing child.
    // The compiler-generated destructor already destroys mChildren recursively.

    void reset();
    void releaseSplitStats();
    void releaseAllSplitStats();
    Node* getLeaf(const std::vector<int> &features);
    double predict() const;
    bool checkIfSplit() const;
    // maxChildren is the largest split this leaf may make. Below 2 it cannot
    // split, so only the statistics for updating its prediction are kept.
    void update(const std::vector<int> &features, const GradHess &gradHess, int maxChildren);
    Split findBestSplit(int maxChildren);
    void applySplit(const Split &split);

    void serialize(std::ostream &os) const;
    void deserialize(std::istream &is, const std::vector<FeatureInfo> &featureInfo,
                     const StreamingGradientTreeOptions &options);

    protected:
    double computeDeltaPrediction(const GradHess &gradHess) const;
    std::vector<GradHessStats> denseStats(std::size_t feature) const;
};

#endif
