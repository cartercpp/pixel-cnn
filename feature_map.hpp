//
// Created by cartercpp on 11/28/26.
//

#pragma once

#include <vector>
#include <cstddef>

struct feature_map
{
    std::size_t m_inputChannels,
                m_rows,
                m_columns;
    std::vector<float> m_data;
};