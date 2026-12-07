#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <omp.h>
#ifndef _OPENMP
#error OpenMP must be enabled when compiling this program.
#endif
#include <chrono>    
#include <cstdio>     
#include <cstdlib>    
#include <cerrno>     
#include <climits>    
#include <new>        
#include <numeric>    
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

const int RGB_CHANNELS = 3;
const int GRAY_CHANNELS = 1;
const int DEFAULT_RUNS = 3;
const int MAX_RUNS = 10000;


void rgbToGray(const unsigned char* rgb,
    unsigned char* gray,
    long long numPixels)
{
    const char* env = std::getenv("OMP_METHOD");
    std::string method = env ? env : "static";

    if (method == "static")
    {
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < numPixels; ++i)
        {
            int red = rgb[3 * i + 0];
            int green = rgb[3 * i + 1];
            int blue = rgb[3 * i + 2];

            gray[i] = static_cast<unsigned char>(
                (299 * red + 587 * green + 114 * blue + 500) / 1000
                );
        }
    }
    else if (method == "dynamic")
    {
#pragma omp parallel for schedule(dynamic, 1024)
        for (long long i = 0; i < numPixels; ++i)
        {
            int red = rgb[3 * i + 0];
            int green = rgb[3 * i + 1];
            int blue = rgb[3 * i + 2];

            gray[i] = static_cast<unsigned char>(
                (299 * red + 587 * green + 114 * blue + 500) / 1000
                );
        }
    }
    else if (method == "guided")
    {
#pragma omp parallel for schedule(guided, 1024)
        for (long long i = 0; i < numPixels; ++i)
        {
            int red = rgb[3 * i + 0];
            int green = rgb[3 * i + 1];
            int blue = rgb[3 * i + 2];

            gray[i] = static_cast<unsigned char>(
                (299 * red + 587 * green + 114 * blue + 500) / 1000
                );
        }
    }
    else if (method == "manual")
    {
#pragma omp parallel
        {
            int threadID = omp_get_thread_num();
            int numThreads = omp_get_num_threads();

            long long start = numPixels * threadID / numThreads;
            long long end = numPixels * (threadID + 1) / numThreads;

            for (long long i = start; i < end; ++i)
            {
                int red = rgb[3 * i + 0];
                int green = rgb[3 * i + 1];
                int blue = rgb[3 * i + 2];

                gray[i] = static_cast<unsigned char>(
                    (299 * red + 587 * green + 114 * blue + 500) / 1000
                    );
            }
        }
    }
    else
    {
        std::abort();
    }
}


long long computeChecksum(const unsigned char* gray, long long numPixels)
{
    long long sum = 0;
    for (long long i = 0; i < numPixels; ++i) {
        sum += gray[i];
    }
    return sum;
}

std::string aspectRatioText(int width, int height)
{
    int divisor = std::gcd(width, height);
    return std::to_string(width / divisor) + ":" + std::to_string(height / divisor);
}

bool parseRuns(const char* text, int& runs)
{
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(text, &end, 10);

    bool noDigits    = (end == text);         // e.g. "abc" or ""
    bool extraChars  = (*end != '\0');        // e.g. "5x"
    bool outOfRange  = (errno == ERANGE) || value < 1 || value > MAX_RUNS;

    if (noDigits || extraChars || outOfRange) {
        return false;
    }
    runs = static_cast<int>(value);
    return true;
}

void printUsage(const char* programName)
{
    std::fprintf(stderr,
        "Usage: %s <input image> <output.png> [runs] [results.csv]\n"
        "  input image : colour PNG or JPG file\n"
        "  output.png  : path for the grayscale PNG output\n"
        "  runs        : number of timed repetitions, 1..%d (default %d)\n"
        "  results.csv : optional, append a result row to this CSV file\n",
        programName, MAX_RUNS, DEFAULT_RUNS);
}

int main(int argc, char* argv[])
{
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "Error: wrong number of arguments.\n");
        printUsage(argv[0]);
        return 1;
    }

    const char* inputPath  = argv[1];
    const char* outputPath = argv[2];
    const char* csvPath    = (argc == 5) ? argv[4] : nullptr;

    int runs = DEFAULT_RUNS;
    if (argc >= 4 && !parseRuns(argv[3], runs)) {
        std::fprintf(stderr, "Error: invalid runs value '%s'. It must be a whole number from 1 to %d.\n",
                     argv[3], MAX_RUNS);
        return 1;
    }

    int width = 0, height = 0, originalChannels = 0;
    unsigned char* rgbImage = stbi_load(inputPath, &width, &height, &originalChannels, RGB_CHANNELS);

    if (rgbImage == nullptr) {
        std::fprintf(stderr, "Error: could not load image '%s' (%s).\n",
                     inputPath, stbi_failure_reason());
        return 1;
    }

    long long numPixels = static_cast<long long>(width) * height;

    unsigned char* grayImage = new (std::nothrow) unsigned char[numPixels];
    if (grayImage == nullptr) {
        std::fprintf(stderr, "Error: not enough memory for a %d x %d grayscale image (%lld bytes).\n",
                     width, height, numPixels);
        stbi_image_free(rgbImage);
        return 1;
    }

    std::printf("Image      : %s\n", inputPath);
    std::printf("Size       : %d x %d (%lld pixels, ratio %s, %d channel(s) in file)\n",
                width, height, numPixels, aspectRatioText(width, height).c_str(), originalChannels);
    omp_set_dynamic(0);
    std::printf("Runs       : %d\n", runs);
    std::printf("Threads    : %d (requested maximum)\n", omp_get_max_threads());

    rgbToGray(rgbImage, grayImage, numPixels);

    using Clock = std::chrono::high_resolution_clock;

    double totalMs = 0.0;
    double bestMs  = 0.0;

    for (int run = 1; run <= runs; ++run) {
        auto start = Clock::now();
        rgbToGray(rgbImage, grayImage, numPixels);
        auto stop = Clock::now();

        double elapsedMs = std::chrono::duration<double, std::milli>(stop - start).count();

        totalMs += elapsedMs;
        if (run == 1 || elapsedMs < bestMs) {
            bestMs = elapsedMs;
        }
        std::printf("  Run %3d  : %10.3f ms\n", run, elapsedMs);
    }

    double averageMs = totalMs / runs;
    long long checksum = computeChecksum(grayImage, numPixels);

    std::printf("Average    : %.3f ms\n", averageMs);
    std::printf("Best       : %.3f ms\n", bestMs);
    std::printf("Checksum   : %lld\n", checksum);

    int rowStrideBytes = width * GRAY_CHANNELS;
    int saveOk = stbi_write_png(outputPath, width, height, GRAY_CHANNELS, grayImage, rowStrideBytes);

    int exitCode = 0;
    if (!saveOk) {
        std::fprintf(stderr, "Error: could not save output image '%s'.\n", outputPath);
        exitCode = 1;
    } else {
        std::printf("Saved      : %s\n", outputPath);
    }

    if (exitCode == 0 && csvPath != nullptr) {
        std::FILE* csvFile = std::fopen(csvPath, "a");
        if (csvFile == nullptr) {
            std::fprintf(stderr, "Error: could not open results file '%s' for writing.\n", csvPath);
            exitCode = 1;
        } else {
            std::fprintf(csvFile, "%d,%d,%s,%lld,%.3f,%.3f,%lld\n",
                         width, height, aspectRatioText(width, height).c_str(),
                         numPixels, averageMs, bestMs, checksum);
            std::fclose(csvFile);
        }
    }

    stbi_image_free(rgbImage);
    delete[] grayImage;

    return exitCode;
}
