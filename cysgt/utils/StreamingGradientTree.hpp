#ifndef SGT
#define SGT
#include <vector>
#include <istream>
#include <ostream>
#include <math.h>
#include "GradHess.hpp"
#include "GradHessStats.hpp"
#include "FeatureInfo.hpp"
#include "StreamingGradientTreeOptions.hpp"
#include "Statistics.hpp"
#include "Split.hpp"
#include "Node.hpp"
#include "Serialization.hpp"

class StreamingGradientTree
{   
    protected :
    double computePValue(const Split &split, int instances);
    int maxChildren(const Node &leaf) const;
    public :
    std::vector<FeatureInfo> mFeatureInfo;
    StreamingGradientTreeOptions mOptions;
    Node *mRoot;
    int mNumNodes;
    int mNumNodeUpdates;
    int mMaxDepth;
    int mNumSplits;

    StreamingGradientTree(const std::vector<FeatureInfo> &featureInfo, const StreamingGradientTreeOptions &options);
    ~StreamingGradientTree();

    // This type owns mRoot, so the implicitly generated copy operations would
    // double-delete. Copy via serialize()/deserialize() instead.
    StreamingGradientTree(const StreamingGradientTree &) = delete;
    StreamingGradientTree& operator=(const StreamingGradientTree &) = delete;

    int getNumNodes();
    int getNumNodeUpdates();
    int getNumSplits();
    int getNumLeaves() const;
    int getDepth();
    void update(const std::vector<int> &features, const GradHess &gradHess);
    double predict(const std::vector<int> &features);

    void serialize(std::ostream &os) const;
    static StreamingGradientTree* deserialize(std::istream &is);
};

#endif
