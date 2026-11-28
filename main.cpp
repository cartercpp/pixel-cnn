// PixelCNN from scratch: generate RGB pixel art, one component at a time.
// Usage: ./pixelcnn [training_steps] [sample_every]
#include "pixel_cnn.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <chrono>
#include <thread>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace
{
    constexpr std::size_t side = 8, colors = 3, levels = 4;
    using rgb = std::array<int, colors>;

    // Two training images: one fixed color per motif.
    // A nonzero background also gives the network a boundary/position cue.
    constexpr std::array<std::array<std::string_view, side>, 2> motifs{{
        {"........", ".##..##.", "########", "########",
         ".######.", "..####..", "...##...", "........"},
        {"........", "..#..#..", "...##...", "..####..",
         ".######.", ".##..##.", ".#....#.", "........"}
    }};
    constexpr rgb background{0, 0, 1};
    constexpr std::array<rgb, 2> palette{{{3, 1, 1}, {1, 2, 3}}};

    feature_map blank_image()
    {
        return {colors, side, side, std::vector<float>(colors * side * side, 0.0f)};
    }

    std::size_t index(std::size_t channel, std::size_t row, std::size_t column)
    {
        return (channel * side + row) * side + column;
    }

    feature_map training_image(std::size_t motif, std::size_t color)
    {
        auto image = blank_image();
        for (std::size_t row = 0; row < side; ++row)
            for (std::size_t column = 0; column < side; ++column)
                for (std::size_t channel = 0; channel < colors; ++channel)
                {
                    const auto& pixel = motifs[motif][row][column] == '#'
                        ? palette[color] : background;
                    image.m_data[index(channel, row, column)] =
                        static_cast<float>(pixel[channel]) / static_cast<float>(levels - 1);
                }
        return image;
    }

    struct layout
    {
        std::size_t width, margin, pixelWidth, pixelHeight, exampleWidth;
    };

    layout terminal_layout()
    {
        std::size_t columns = 80, rows = 44;
#if defined(__linux__) || defined(__APPLE__)
        winsize size{};
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0)
        {
            if (size.ws_col) columns = size.ws_col;
            if (size.ws_row) rows = size.ws_row;
        }
#endif
        if (columns < 32 || rows < 31)
            throw std::runtime_error("Use a terminal at least 32 columns by 31 rows");
        // Use larger square-ish cells when the terminal has space.
        const std::size_t height = rows >= 47 && columns >= 60 ? 3 : rows >= 39 && columns >= 44 ? 2 : 1;
        const std::size_t width = height == 3 ? 7 : height == 2 ? 5 : 2;
        const std::size_t panel = std::min(columns, std::max<std::size_t>(32, side * width + 4));
        const std::size_t example = panel >= 52 ? 3 : panel >= 36 ? 2 : 1;
        return {panel, (columns - panel) / 2, width, height, example};
    }

    void centered(std::ostream& out, std::string_view text, const layout& l,
                  std::string_view style = "\033[0m")
    {
        out << std::string(l.margin + (text.size() < l.width ? (l.width - text.size()) / 2 : 0), ' ')
            << style << text << "\033[0m\n";
    }

    int byte(float value)
    {
        if (!std::isfinite(value)) return 0;
        return static_cast<int>(std::lround(255.0f * std::clamp(value, 0.0f, 1.0f)));
    }

    void pixel(std::ostream& out, const feature_map& image, std::size_t row,
               std::size_t column, std::size_t width)
    {
        out << "\033[48;2;" << byte(image.m_data[index(0, row, column)])
                << ';' << byte(image.m_data[index(1, row, column)])
                << ';' << byte(image.m_data[index(2, row, column)]) << 'm';
        out << std::string(width, ' ');
    }

    void examples(std::ostream& out, const layout& l)
    {
        const auto a = training_image(0, 0), b = training_image(1, 1);
        const std::size_t gap = 4, imageWidth = side * l.exampleWidth;
        const std::string pad(l.margin + (l.width - (2 * imageWidth + gap)) / 2, ' ');
        for (std::size_t row = 0; row < side; ++row)
        {
            out << pad;
            for (std::size_t column = 0; column < side; ++column) pixel(out, a, row, column, l.exampleWidth);
            out << "\033[0m" << std::string(gap, ' ');
            for (std::size_t column = 0; column < side; ++column) pixel(out, b, row, column, l.exampleWidth);
            out << "\033[0m\n";
        }
    }

    void generated(std::ostream& out, const feature_map& image, const layout& l)
    {
        const std::string pad(l.margin + (l.width - side * l.pixelWidth) / 2, ' ');
        for (std::size_t row = 0; row < side; ++row)
            for (std::size_t repeat = 0; repeat < l.pixelHeight; ++repeat)
            {
                out << pad;
                for (std::size_t column = 0; column < side; ++column)
                    pixel(out, image, row, column, l.pixelWidth);
                out << "\033[0m\n";
            }
    }

    void screen(const feature_map& sample, std::size_t step, std::size_t total,
                std::size_t sampleStep,
                std::size_t sampleNumber = 0)
    {
        std::ostringstream out;
        const auto l = terminal_layout();
        constexpr auto bold = "\033[1;97m";
        constexpr auto accent = "\033[1;38;2;85;220;255m";
        out << "\033[H\033[0m";
        centered(out, "PIXELCNN", l, bold);
        centered(out, "From scratch in C++", l);
        out << '\n';
        centered(out, "TRAINING DATA  /  2 IMAGES", l, accent);
        examples(out, l);
        out << '\n';
        centered(out, sampleStep == 0 ? "BEFORE TRAINING" : "GENERATED BY AI", l, accent);
        generated(out, sample, l);
        centered(out, "Sample after " + std::to_string(sampleStep) + " updates" +
                 (sampleNumber ? "  /  #" + std::to_string(sampleNumber) : ""), l);
        out << '\n';
        constexpr std::size_t barWidth = 28;
        const auto done = static_cast<std::size_t>(static_cast<double>(step) / total * barWidth);
        out << std::string(l.margin + (l.width - barWidth) / 2, ' ')
            << "\033[48;2;55;205;210m" << std::string(done, ' ')
            << "\033[48;2;38;44;55m" << std::string(barWidth - done, ' ') << "\033[0m\n";
        centered(out, "TRAINING  " + std::to_string(step) + " / " + std::to_string(total), l, bold);
        centered(out, "R > G > B  /  One pixel at a time", l);
        out << "\033[J";
        std::cout << out.str() << std::flush;
    }

    struct terminal_guard
    {
        terminal_guard() { std::cout << "\033[2J\033[H\033[?25l" << std::flush; }
        ~terminal_guard() { std::cout << "\033[0m\033[?25h\n" << std::flush; }
    };

    std::size_t sample_errors(const feature_map& image)
    {
        std::size_t best = image.m_data.size();
        for (std::size_t m = 0; m < motifs.size(); ++m)
            {
                const auto target = training_image(m, m);
                std::size_t errors = 0;
                for (std::size_t i = 0; i < image.m_data.size(); ++i)
                    errors += std::abs(image.m_data[i] - target.m_data[i]) > 0.01f;
                best = std::min(best, errors);
            }
        return best;
    }
}

int main(int argc, char** argv)
{
    try
    {
        const bool verify = argc > 1 && std::string_view(argv[1]) == "--verify";
        const int start = verify ? 2 : 1;
        const std::size_t steps = argc > start ? std::stoull(argv[start]) : 30000;
        const std::size_t sampleEvery = argc > start + 1 ? std::stoull(argv[start + 1]) : 3000;
        if (!steps || !sampleEvery) throw std::invalid_argument("Steps must be positive");

        // Tuned for the original SGD implementation, NOT Adam.
        pixel_cnn model({3, 18, 18, 18, colors * levels}, {7, 5, 3, 1}, 0.04f);
        std::mt19937_64 rng{42};
        std::uniform_int_distribution<std::size_t> motif(0, motifs.size() - 1);
        const std::array<feature_map, 2> dataset{training_image(0, 0), training_image(1, 1)};
        auto train = [&] { model.fit(dataset[motif(rng)]); };

        if (verify)
        {
            for (std::size_t step = 0; step < steps; ++step) train();
            std::size_t exact = 0, errors = 0;
            for (std::size_t i = 0; i < 8; ++i)
            {
                const auto e = sample_errors(model.predict(blank_image()));
                exact += e == 0;
                errors += e;
                std::cout << "Sample " << i + 1 << ": " << e << " differing RGB components\n";
            }
            std::cout << exact << "/8 exact matches; " << errors << " differing RGB components total.\n";
            return 0;
        }

        terminal_guard terminal;
        auto sample = model.predict(blank_image());
        std::size_t sampleStep = 0;
        screen(sample, 0, steps, 0);
        for (std::size_t step = 1; step <= steps; ++step)
        {
            train();
            if (step % sampleEvery == 0 || step == steps)
            {
                sample = model.predict(blank_image());
                sampleStep = step;
                screen(sample, step, steps, sampleStep);
            }
            else if (step % 200 == 0)
                screen(sample, step, steps, sampleStep);
        }
        // Show consecutive genuine samples, not the best of a batch.
        for (std::size_t i = 1; i <= 3; ++i)
        {
            screen(model.predict(blank_image()), steps, steps, steps, i);
            std::this_thread::sleep_for(std::chrono::milliseconds(1300));
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}