#include <iostream>
#include <filesystem>
#include <vector>
#include <fstream>
#include <iomanip>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace fs = std::filesystem;

// Convert RGBA/RGB → grayscale safely (handles transparency)
float to_grayscale(unsigned char* data, int idx, int channels) {
    if (channels == 4) {
        float r = data[idx];
        float g = data[idx + 1];
        float b = data[idx + 2];
        float a = data[idx + 3] / 255.0f;

        // Blend onto white background
        float gray = (0.299f*r + 0.587f*g + 0.114f*b) * a + (1.0f - a) * 255.0f;
        return gray / 255.0f;
    }
    else if (channels == 3) {
        float r = data[idx];
        float g = data[idx + 1];
        float b = data[idx + 2];

        float gray = (0.299f*r + 0.587f*g + 0.114f*b);
        return gray / 255.0f;
    }
    else {
        return data[idx] / 255.0f;
    }
}

int main() {
    std::string baseFolder = "Numbers/Train";
    std::ofstream out("datasetTrain.cpp");

    if (!out.is_open()) {
        std::cerr << "Failed to open output file\n";
        return 1;
    }

    out << "#include <vector>\n\n";
    out << "std::vector<std::vector<float>> images = {\n";
    out << std::fixed << std::setprecision(6);

    std::vector<int> labels;
    bool firstImage = true;

    for (int digit = 0; digit <= 9; digit++) {
        std::string folder = baseFolder + "/" + std::to_string(digit);

        if (!fs::exists(folder)) {
            std::cerr << "Missing folder: " << folder << "\n";
            continue;
        }

        for (const auto& entry : fs::directory_iterator(folder)) {
            if (!entry.is_regular_file()) continue;

            std::string path = entry.path().string();

            int w, h, channels;
            unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 0);

            if (!data) {
                std::cerr << "Failed to load: " << path << "\n";
                continue;
            }

            if (!firstImage) out << ",\n";
            firstImage = false;

            out << "    {";

            for (int i = 0; i < w * h; i++) {
                int idx = i * channels;
                float val = to_grayscale(data, idx, channels);

                out << val;
                if (i != w * h - 1) out << ", ";
            }

            out << "}";

            labels.push_back(digit);

            stbi_image_free(data);
        }
    }

    out << "\n};\n\n";

    // Write labels
    out << "std::vector<int> labels = {";
    for (size_t i = 0; i < labels.size(); i++) {
        out << labels[i];
        if (i != labels.size() - 1) out << ", ";
    }
    out << "};\n";

    out.close();

    std::cout << "Dataset created! Total samples: " << labels.size() << "\n";
    return 0;
}