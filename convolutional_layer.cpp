//
// Created by cartercpp on 11/28/26.
//

#include "convolutional_layer.hpp"
#include <vector>
#include <mdspan>
#include <ranges>
#include <random>
#include <algorithm>
#include <utility>
#include <cstddef>
#include <cmath>
#include "feature_map.hpp"

float convolutional_layer::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float convolutional_layer::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

feature_map convolutional_layer::forward(const feature_map& image)
{
    const std::size_t imageRows = image.m_rows,
                      imageColumns = image.m_columns;

    const std::size_t outputRows = (imageRows + 2 * m_padding - m_filterSize) / m_stride + 1,
                      outputColumns = (imageColumns + 2 * m_padding - m_filterSize) / m_stride + 1;
    std::vector<float> outputFeatureMap;
    outputFeatureMap.reserve(m_filters * outputRows * outputColumns);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t paddedRow = 0; paddedRow + m_filterSize <= imageRows + 2 * m_padding; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_filterSize <= imageColumns + 2 * m_padding; paddedColumn += m_stride)
            {
                float activationValue = m_filterBiases[filter];

                for (std::size_t iter = 0; iter < m_filterSize * m_filterSize; ++iter)
                {
                    const auto row = static_cast<std::ptrdiff_t>(paddedRow)
                                    - static_cast<std::ptrdiff_t>(m_padding)
                                    + static_cast<std::ptrdiff_t>(iter / m_filterSize);

                    const auto column = static_cast<std::ptrdiff_t>(paddedColumn)
                                        - static_cast<std::ptrdiff_t>(m_padding)
                                        + static_cast<std::ptrdiff_t>(iter % m_filterSize);

                    if ((row < 0) || (row >= imageRows) || (column < 0) || (column >= imageColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        if (std::mdspan(m_mask.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                            [filter, inputChannel, iter / m_filterSize, iter % m_filterSize] == 0)
                            continue;

                        const float input = std::mdspan(image.m_data.data(), m_inputChannels, imageRows, imageColumns)
                                            [inputChannel, row, column];

                        const float weight = std::mdspan(m_filterWeights.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                                             [filter, inputChannel, iter / m_filterSize, iter % m_filterSize];

                        activationValue += input * weight;
                    }
                }

                if (m_applyRelu)
                    activationValue = Relu(activationValue);

                outputFeatureMap.push_back(activationValue);
            }

    m_cachedOutput = outputFeatureMap;

    return feature_map{
                .m_inputChannels = m_filters,
                .m_rows = outputRows,
                .m_columns = outputColumns,
                .m_data = std::move(outputFeatureMap)
            };
}

feature_map convolutional_layer::backward(const feature_map& image, const feature_map& gradient)
{
    const std::size_t imageRows = image.m_rows,
                      imageColumns = image.m_columns,
                      outputRows = (imageRows + 2 * m_padding - m_filterSize) / m_stride + 1,
                      outputColumns = (imageColumns + 2 * m_padding - m_filterSize) / m_stride + 1;

    std::vector<float> imageGradient(m_inputChannels * imageRows * imageColumns, 0.0f);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t paddedRow = 0; paddedRow + m_filterSize <= imageRows + 2 * m_padding; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_filterSize <= imageColumns + 2 * m_padding; paddedColumn += m_stride)
            {
                const float activationValue = std::mdspan(m_cachedOutput.data(), m_filters, outputRows, outputColumns)
                                                [filter, paddedRow / m_stride, paddedColumn / m_stride];

                const float correspondingGradient = std::mdspan(gradient.m_data.data(), m_filters, outputRows, outputColumns)
                                                    [filter, paddedRow / m_stride, paddedColumn / m_stride]
                                                    * (m_applyRelu ? ReluDerivative(activationValue) : 1.0f);

                m_filterBiasGradients[filter] += correspondingGradient;

                for (std::size_t iter = 0; iter < m_filterSize * m_filterSize; ++iter)
                {
                    const auto row = static_cast<std::ptrdiff_t>(paddedRow)
                                    - static_cast<std::ptrdiff_t>(m_padding)
                                    + static_cast<std::ptrdiff_t>(iter / m_filterSize);

                    const auto column = static_cast<std::ptrdiff_t>(paddedColumn)
                                        - static_cast<std::ptrdiff_t>(m_padding)
                                        + static_cast<std::ptrdiff_t>(iter % m_filterSize);

                    if ((row < 0) || (row >= imageRows) || (column < 0) || (column >= imageColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        if (std::mdspan(m_mask.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                            [filter, inputChannel, iter / m_filterSize, iter % m_filterSize] == 0)
                            continue;

                        const float input = std::mdspan(image.m_data.data(), m_inputChannels, imageRows, imageColumns)
                                            [inputChannel, row, column];

                        std::mdspan(m_filterWeightGradients.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                            [filter, inputChannel, iter / m_filterSize, iter % m_filterSize] += correspondingGradient * input;

                        const float weight = std::mdspan(m_filterWeights.data(), m_filters, m_inputChannels, m_filterSize, m_filterSize)
                                             [filter, inputChannel, iter / m_filterSize, iter % m_filterSize];

                        std::mdspan(imageGradient.data(), m_inputChannels, imageRows, imageColumns)
                            [inputChannel, row, column] += weight * correspondingGradient;
                    }
                }
            }

    return feature_map{
                .m_inputChannels = m_inputChannels,
                .m_rows = imageRows,
                .m_columns = imageColumns,
                .m_data = std::move(imageGradient)
            };
}

void convolutional_layer::update_weights_and_biases()
{
    for (std::size_t i = 0; i < m_filterWeights.size(); ++i)
        m_filterWeights[i] -= m_learningRate * m_filterWeightGradients[i];

    for (std::size_t i = 0; i < m_filterBiases.size(); ++i)
        m_filterBiases[i] -= m_learningRate * m_filterBiasGradients[i];

    zero_gradients();
}

void convolutional_layer::zero_gradients()
{
    std::ranges::for_each(m_filterWeightGradients, [](float& gradientRef){gradientRef = 0.0f;});
    std::ranges::for_each(m_filterBiasGradients, [](float& gradientRef){gradientRef = 0.0f;});
}

convolutional_layer::convolutional_layer(
    std::size_t inputChannels,
    std::size_t filters,
    std::size_t filterSize,
    float learningRate,
    bool maskA,
    bool applyRelu
)
    : m_learningRate(learningRate),
      m_applyRelu(applyRelu),
      m_inputChannels(inputChannels),
      m_filters(filters),
      m_filterSize(filterSize),
      m_stride(1),
      m_padding(filterSize / 2)
{
    const std::size_t kernelArea = m_filterSize * m_filterSize;
    const std::size_t numWeights = m_filters * m_inputChannels * kernelArea;

    m_filterWeights.resize(numWeights, 0.0f);
    m_filterWeightGradients.resize(numWeights, 0.0f);

    m_filterBiases.resize(m_filters, 0.0f);
    m_filterBiasGradients.resize(m_filters, 0.0f);

    m_mask.resize(numWeights, 0);

    auto mask = std::mdspan(
        m_mask.data(),
        m_filters,
        m_inputChannels,
        m_filterSize,
        m_filterSize
    );

    auto weights = std::mdspan(
        m_filterWeights.data(),
        m_filters,
        m_inputChannels,
        m_filterSize,
        m_filterSize
    );

    std::mt19937_64 rng{std::random_device{}()};

    const std::size_t center = kernelArea / 2;

    for (std::size_t filter = 0; filter < m_filters; ++filter)
    {
        const std::size_t outputGroup = filter / (m_filters / 3);

        std::size_t fanIn = 0;

        for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
        {
            const std::size_t inputGroup = inputChannel / (m_inputChannels / 3);

            for (std::size_t iter = 0; iter < kernelArea; ++iter)
            {
                bool allowed = false;

                if (iter < center)
                    allowed = true;
                else if (iter == center)
                    allowed = maskA
                        ? inputGroup < outputGroup
                        : inputGroup <= outputGroup;

                mask[filter, inputChannel,
                     iter / m_filterSize,
                     iter % m_filterSize] = allowed;

                fanIn += allowed;
            }
        }

        if (fanIn == 0)
            continue;

        std::normal_distribution<float> dist(
            0.0f,
            std::sqrt(
                (m_applyRelu ? 2.0f : 1.0f)
                / static_cast<float>(fanIn)
            )
        );

        for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
            for (std::size_t iter = 0; iter < kernelArea; ++iter)
                if (mask[filter, inputChannel, iter / m_filterSize, iter % m_filterSize])
                    weights[filter, inputChannel, iter / m_filterSize, iter % m_filterSize] = dist(rng);
    }
}