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
    Node* getLeaf(const std::vector<int> &features);
    double predict() const;
    bool checkIfSplit() const;
    void update(const std::vector<int> &features, const GradHess &gradHess);
    Split findBestSplit();
    void applySplit(const Split &split);

    void serialize(std::ostream &os) const;
    void deserialize(std::istream &is, const std::vector<FeatureInfo> &featureInfo,
                     const StreamingGradientTreeOptions &options);

    protected:
    double computeDeltaPrediction(const GradHess &gradHess) const;
};

#endif
