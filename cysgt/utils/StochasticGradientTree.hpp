#ifndef STOCHGT
#define STOCHGT

#include <vector>
#include <string>
#include "StreamingGradientTree.hpp"
#include "StreamingGradientTreeOptions.hpp"
#include "FeatureInfo.hpp"
#include "SoftmaxCrossEntropy.hpp"
#include "SquaredError.hpp"

class StochasticGradientTree
{
    public:
        StreamingGradientTreeOptions options;
        StreamingGradientTree *tree;
        SoftmaxCrossEntropy softmaxObjective;
        SquaredError squaredObjective;
        std::vector<FeatureInfo> featureInfo;
        FeatureInfo fInfo;
        std::string obType;
        std::vector<int> buckets;
        int bins;
        int batchSize;
        int epochs;
        double mLambda;
        double gamma;
        std::vector<double> upper_bounds;
        std::vector<double> lower_bounds;
        double learning_rate;
        bool MinMaxProvided;

        // Default-constructed instances exist only to be filled in by
        // deserialize(); they carry no tree until then.
        StochasticGradientTree();
        StochasticGradientTree(std::string ob, int binNo, int batch_size, int epochNo, double l, double g,
                               std::vector<double> upper, std::vector<double> lower, double lr,
                               int maxDepth, int maxLeaves);
        ~StochasticGradientTree();

        // Owns `tree`. Copying would double-delete it.
        StochasticGradientTree(const StochasticGradientTree &) = delete;
        StochasticGradientTree& operator=(const StochasticGradientTree &) = delete;

        int getEpochs();
        void setEpochs(int ep);
        int getBins();
        void setBins(int b);
        void setFit(bool fit);
        bool getFit();
        void setTrainBatchSize(int bs);
        int getTrainBatchSize();
        void setLambda(double l);
        double getLambda();
        void setGamma(double g);
        double getGamma();
        int getDepth();
        int getTotalNodes();
        int getMaxDepth();
        int getMaxLeaves();
        void setLearningRate(double lr);
        double getLearningRate();
        void setBounds(const std::vector<double> &u, const std::vector<double> &l);
        int getIsFit();
        int getClassifierType();
        std::vector<std::vector<int>> createFeatures(const std::vector<std::vector<double>> &X,
                                                     const std::vector<double> &u,
                                                     const std::vector<double> &l);
        std::vector<int> discretize(const std::vector<double> &observations);
        void train(const std::vector<int> &x, double y);
        void fit(const std::vector<std::vector<double>> &X, const std::vector<double> &y);
        std::vector<std::vector<double>> predictProba(const std::vector<std::vector<double>> &X);

        // Full round-trippable state, including the tree topology and the
        // per-leaf split statistics, as a versioned text blob.
        std::string serialize() const;
        void deserialize(const std::string &state);

    private:
        bool isFit;
        size_t samplesSeen;

};
#endif
