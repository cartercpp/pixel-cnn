//
// Created by cartercpp on 11/28/26.
//

#pragma once

#include <vector>
#include "feature_map.hpp"
#include "convolutional_layer.hpp"

class pixel_cnn
{
public:

    // CONSTRUCTORS

    explicit pixel_cnn(
        const std::vector<std::size_t> &layerChannels,
        const std::vector<std::size_t> &filterSizes,
        float learningRate
    );

    // METHODS

    feature_map predict(feature_map image);
    void fit(const feature_map& image);

private:

    std::vector<convolutional_layer> m_convLayers;
};