// ============================================================================
//  grayscale_seq.cpp
//  Sequential (single-core) RGB-to-grayscale image conversion
//
//  Parallel and Distributed Computing assignment - BASELINE version.
//  The OpenMP, MPI and CUDA versions are compared against this program.
//
//  Usage:
//      ./grayscale_seq <input image> <output.png> [runs] [results.csv]
//
//      input image  : a colour PNG or JPG file
//      output.png   : where the grayscale PNG is saved
//      runs         : how many times to repeat the timed conversion (default 5)
//      results.csv  : (optional) append one result row to this CSV file.
//                     The batch scripts run_all.sh / run_all.bat use this.
//
//  Compile:
//      g++ -O2 -std=c++17 grayscale_seq.cpp -o grayscale_seq
// ============================================================================

// Visual Studio (MSVC) treats the standard fopen() as "unsafe" and, with its
// default SDL checks, refuses to compile it. This line turns that check off.
// It has no effect on g++.
#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <chrono>    // std::chrono::high_resolution_clock for timing
#include <cstdio>     // std::printf, std::fprintf, std::FILE
#include <cstdlib>    // std::strtol
#include <cerrno>     // errno, to detect overflow in std::strtol
#include <climits>    // INT_MAX
#include <new>        // std::nothrow
#include <numeric>    // std::gcd (for the aspect ratio text)
#include <string>

// stb_image is a "single-header" library. Defining *_IMPLEMENTATION in
// exactly ONE .cpp file tells the header to include the actual function code,
// not just the declarations.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Each pixel in the input has 3 bytes: Red, Green, Blue.
const int RGB_CHANNELS = 3;
// The output has 1 byte per pixel: the gray value.
const int GRAY_CHANNELS = 1;
// Default number of timed repetitions if the user does not give one.
const int DEFAULT_RUNS = 5;
// Upper limit for runs, so a typo like "500000000" does not run forever.
const int MAX_RUNS = 10000;

// ----------------------------------------------------------------------------
//  rgbToGray  --  THE PART TO PARALLELISE
//
//  Converts an RGB image to grayscale with the ITU-R BT.601 formula:
//      Gray = 0.299*R + 0.587*G + 0.114*B
//
//  We use INTEGER maths instead of floating point:
//      Gray = (299*R + 587*G + 114*B + 500) / 1000
//
//  Why integers?
//    - Floating-point results can differ slightly between CPUs, compilers and
//      GPUs (rounding, fused multiply-add, etc.). Integer maths gives exactly
//      the same answer everywhere, so the sequential, OpenMP, MPI and CUDA
//      versions will produce identical images and identical checksums.
//    - Adding 500 before dividing by 1000 rounds to the nearest whole number
//      instead of always rounding down.
//    - The largest possible value is (299+587+114)*255 + 500 = 255500, which
//      fits easily in an int, and the result is always 0..255.
//
//  Parameters:
//    rgb       : input, numPixels*3 bytes laid out as R,G,B,R,G,B,...
//    gray      : output, numPixels bytes (one gray value per pixel)
//    numPixels : width * height
//
//  Every pixel is independent of every other pixel, which is why this loop
//  is "embarrassingly parallel" and easy to split across cores or GPU threads.
// ----------------------------------------------------------------------------
void rgbToGray(const unsigned char* rgb, unsigned char* gray, long long numPixels)
{
    for (long long i = 0; i < numPixels; ++i) {
        // Pixel i starts at byte 3*i in the RGB array.
        int red   = rgb[3 * i + 0];
        int green = rgb[3 * i + 1];
        int blue  = rgb[3 * i + 2];

        gray[i] = static_cast<unsigned char>((299 * red + 587 * green + 114 * blue + 500) / 1000);
    }
}

// ----------------------------------------------------------------------------
//  computeChecksum
//  Adds up every gray pixel value. If two versions of the program (e.g.
//  sequential and CUDA) print the same checksum for the same image, their
//  outputs are (almost certainly) identical.
//  For the largest test image: 255 * 302,500,000 pixels = about 77 billion, so we need a
//  64-bit integer (long long), not a 32-bit int.
// ----------------------------------------------------------------------------
long long computeChecksum(const unsigned char* gray, long long numPixels)
{
    long long sum = 0;
    for (long long i = 0; i < numPixels; ++i) {
        sum += gray[i];
    }
    return sum;
}

// ----------------------------------------------------------------------------
//  aspectRatioText
//  Turns width and height into a simplified ratio string, e.g. 20000x2000 -> "10:1".
// ----------------------------------------------------------------------------
std::string aspectRatioText(int width, int height)
{
    int divisor = std::gcd(width, height);
    return std::to_string(width / divisor) + ":" + std::to_string(height / divisor);
}

// ----------------------------------------------------------------------------
//  parseRuns
//  Safely converts the "runs" command-line text into a number.
//  Returns true on success. Rejects things like "abc", "5x", "0", "-3".
// ----------------------------------------------------------------------------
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
    // ------------------------------------------------------------------------
    // 1. Read and check the command-line arguments
    // ------------------------------------------------------------------------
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

    // ------------------------------------------------------------------------
    // 2. Load the input image (NOT timed)
    //    The last argument "RGB_CHANNELS" forces stb_image to give us exactly
    //    3 channels, even if the file is grayscale or has transparency (RGBA).
    //    originalChannels tells us how many channels the file really had.
    // ------------------------------------------------------------------------
    int width = 0, height = 0, originalChannels = 0;
    unsigned char* rgbImage = stbi_load(inputPath, &width, &height, &originalChannels, RGB_CHANNELS);

    if (rgbImage == nullptr) {
        // stbi_failure_reason() explains why, e.g. "can't fopen" (missing
        // file) or "unknown image type" (not a valid PNG/JPG).
        std::fprintf(stderr, "Error: could not load image '%s' (%s).\n",
                     inputPath, stbi_failure_reason());
        return 1;
    }

    // Use long long so width*height cannot overflow for very large images.
    long long numPixels = static_cast<long long>(width) * height;

    // ------------------------------------------------------------------------
    // 3. Allocate memory for the grayscale output (1 byte per pixel)
    //    "new (std::nothrow)" returns nullptr instead of throwing an exception
    //    when there is not enough memory, so we can print a clear message.
    // ------------------------------------------------------------------------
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
    std::printf("Runs       : %d\n", runs);

    // ------------------------------------------------------------------------
    // 4. Warm-up run (NOT timed)
    //    The very first pass is often slower because the memory pages are
    //    touched for the first time and the CPU caches are empty. Doing one
    //    untimed pass first makes the timed results fairer and more stable.
    // ------------------------------------------------------------------------
    rgbToGray(rgbImage, grayImage, numPixels);

    // ------------------------------------------------------------------------
    // 5. Timed runs: time ONLY the grayscale conversion
    // ------------------------------------------------------------------------
    using Clock = std::chrono::high_resolution_clock;

    double totalMs = 0.0;
    double bestMs  = 0.0;

    for (int run = 1; run <= runs; ++run) {
        auto start = Clock::now();
        rgbToGray(rgbImage, grayImage, numPixels);
        auto stop = Clock::now();

        // Convert the time difference into milliseconds as a decimal number.
        double elapsedMs = std::chrono::duration<double, std::milli>(stop - start).count();

        totalMs += elapsedMs;
        if (run == 1 || elapsedMs < bestMs) {
            bestMs = elapsedMs;
        }
        std::printf("  Run %3d  : %10.3f ms\n", run, elapsedMs);
    }

    double averageMs = totalMs / runs;

    // ------------------------------------------------------------------------
    // 6. Verification checksum
    // ------------------------------------------------------------------------
    long long checksum = computeChecksum(grayImage, numPixels);

    std::printf("Average    : %.3f ms\n", averageMs);
    std::printf("Best       : %.3f ms\n", bestMs);
    std::printf("Checksum   : %lld\n", checksum);

    // ------------------------------------------------------------------------
    // 7. Save the grayscale image as a 1-channel PNG (NOT timed)
    //    The "stride" is the number of bytes in one row: width * 1 channel.
    //    stbi_write_png returns 0 if it fails (e.g. folder does not exist,
    //    no permission, disk full).
    // ------------------------------------------------------------------------
    int rowStrideBytes = width * GRAY_CHANNELS;
    int saveOk = stbi_write_png(outputPath, width, height, GRAY_CHANNELS, grayImage, rowStrideBytes);

    int exitCode = 0;
    if (!saveOk) {
        std::fprintf(stderr, "Error: could not save output image '%s'.\n", outputPath);
        exitCode = 1;
    } else {
        std::printf("Saved      : %s\n", outputPath);
    }

    // ------------------------------------------------------------------------
    // 8. Optionally append one row to the CSV results file
    //    Columns: Width, Height, Ratio, Pixels, Average Time (ms),
    //             Best Time (ms), Checksum
    //    (The batch script writes the header line once.)
    // ------------------------------------------------------------------------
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

    // ------------------------------------------------------------------------
    // 9. Free all memory
    //    stbi_load allocated rgbImage, so it must be freed with stbi_image_free.
    //    We allocated grayImage with new[], so it is freed with delete[].
    // ------------------------------------------------------------------------
    stbi_image_free(rgbImage);
    delete[] grayImage;

    return exitCode;
}
