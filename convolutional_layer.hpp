//
// Created by cartercpp on 11/28/26.
//

#pragma once

#include <vector>
#include <cstddef>
#include "feature_map.hpp"

class convolutional_layer
{
public:

    // CONSTRUCTORS

    explicit convolutional_layer(
        std::size_t inputChannels,
        std::size_t filters,
        std::size_t filterSize,
        float learningRate,
        bool maskA,
        bool applyRelu
    );

    // METHODS

    feature_map forward(const feature_map& image);
        //pre(image.m_inputChannels == m_inputChannels);

    feature_map backward(
        const feature_map& image,
        const feature_map& gradient
    );

    void update_weights_and_biases();
    void zero_gradients();

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;

    std::vector<float> m_filterWeights,
                       m_filterWeightGradients,
                       m_filterBiases,
                       m_filterBiasGradients,
                       m_cachedOutput;
    std::vector<int> m_mask;
    float m_learningRate;
    bool m_applyRelu;
    std::size_t m_inputChannels,
                m_filters,
                m_filterSize,
                m_stride,
                m_padding;
};