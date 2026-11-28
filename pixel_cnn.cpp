//
// Created by cartercpp on 11/28/26.
//

#include "pixel_cnn.hpp"
#include "feature_map.hpp"
#include "convolutional_layer.hpp"
#include <ranges>
#include <algorithm>
#include <vector>
#include <random>
#include <limits>
#include <mdspan>
#include <cstddef>
#include <cmath>

feature_map pixel_cnn::predict(feature_map image)
{
    std::mt19937_64 rng{std::random_device{}()};

    for (std::size_t row = 0; row < image.m_rows; ++row)
        for (std::size_t column = 0; column < image.m_columns; ++column)
            for (std::size_t inputChannel = 0; inputChannel < image.m_inputChannels; ++inputChannel)
            {
                feature_map map{image};

                for (std::size_t i = 0; i < m_convLayers.size(); ++i)
                    map = m_convLayers[i].forward(map);

                const std::size_t numIntensities = map.m_inputChannels / image.m_inputChannels;
                auto logits = std::mdspan(map.m_data.data(), map.m_inputChannels, map.m_rows, map.m_columns);

                std::vector<float> probabilities;
                probabilities.reserve(numIntensities);

                for (std::size_t i = 0; i < numIntensities; ++i)
                    probabilities.emplace_back(logits[inputChannel * numIntensities + i, row, column]);

                const float maxLogit = std::ranges::max(probabilities);
                float softmaxSum = 0.0f;
                for (std::size_t i = 0; i < probabilities.size(); ++i)
                {
                    probabilities[i] -= maxLogit;
                    probabilities[i] = std::exp(probabilities[i]);
                    softmaxSum += probabilities[i];
                }

                for (std::size_t i = 0; i < probabilities.size(); ++i)
                    probabilities[i] /= softmaxSum;

                std::discrete_distribution<std::size_t> dist(probabilities.begin(), probabilities.end());

                std::mdspan(image.m_data.data(), image.m_inputChannels, image.m_rows, image.m_columns)
                [inputChannel, row, column] = static_cast<float>(dist(rng)) / static_cast<float>(numIntensities - 1);
            }

    return image;
}

void pixel_cnn::fit(const feature_map& image)
{
    std::vector<feature_map> activations;
    activations.reserve(m_convLayers.size() + 1);
    activations.push_back(image);

    for (std::size_t i = 0; i < m_convLayers.size(); ++i)
        activations.emplace_back(m_convLayers[i].forward(activations.back()));

    const feature_map& prediction = activations.back();

    feature_map gradient{prediction};

    const std::size_t numIntensities = prediction.m_inputChannels / image.m_inputChannels;

    auto logitGradients = std::mdspan(gradient.m_data.data(), gradient.m_inputChannels, gradient.m_rows, gradient.m_columns);

    auto targets = std::mdspan(image.m_data.data(), image.m_inputChannels, image.m_rows, image.m_columns);

    for (std::size_t row = 0; row < image.m_rows; ++row)
        for (std::size_t column = 0; column < image.m_columns; ++column)
            for (std::size_t channel = 0; channel < image.m_inputChannels; ++channel)
            {
                const std::size_t offset = channel * numIntensities;

                float maxLogit = std::numeric_limits<float>::lowest();
                for (std::size_t i = 0; i < numIntensities; ++i)
                    maxLogit = std::max(maxLogit, logitGradients[offset + i, row, column]);

                float softmaxSum = 0.0f;
                for (std::size_t i = 0; i < numIntensities; ++i)
                {
                    float& valueRef = logitGradients[offset + i, row, column];
                    valueRef = std::exp(valueRef - maxLogit);
                    softmaxSum += valueRef;
                }

                for (std::size_t i = 0; i < numIntensities; ++i)
                    logitGradients[offset + i, row, column] /= softmaxSum;

                const auto target = static_cast<std::size_t>(
                    std::round(targets[channel, row, column] * static_cast<float>(numIntensities - 1))
                );
                logitGradients[offset + target, row, column] -= 1.0f;
            }

    for (float& gradientRef : gradient.m_data)
        gradientRef /= image.m_data.size();

    for (std::size_t i = m_convLayers.size(); i-- > 0;)
    {
        gradient = m_convLayers[i].backward(activations[i], gradient);
        m_convLayers[i].update_weights_and_biases();
    }
}

pixel_cnn::pixel_cnn(
    const std::vector<std::size_t>& layerChannels,
    const std::vector<std::size_t>& filterSizes,
    float learningRate
)
{
    m_convLayers.reserve(filterSizes.size());

    for (std::size_t i = 0; i < filterSizes.size(); ++i)
        m_convLayers.emplace_back(
            layerChannels[i],
            layerChannels[i + 1],
            filterSizes[i],
            learningRate,
            i == 0,
            i != filterSizes.size() - 1
        );
}