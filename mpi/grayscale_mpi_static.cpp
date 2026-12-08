// RGB-to-grayscale conversion using MPI (C++17).
// Based on grayscale_seq.cpp; the conversion formula and CSV format are unchanged.
// Linux: mpic++ -O2 -std=c++17 grayscale_mpi.cpp -o grayscale_mpi
// Usage: mpiexec -n 4 grayscale_mpi <input> <output.png> [runs] [results.csv]
#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <new>
#include <numeric>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

const int RGB_CHANNELS = 3;
// The output has 1 byte per pixel: the gray value.
const int GRAY_CHANNELS = 1;
// Default number of timed repetitions if the user does not give one.
const int DEFAULT_RUNS = 3;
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
    // 1. Initialise MPI and identify each process.
    MPI_Init(&argc, &argv);
    int rank = 0, numProcesses = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcesses);
    const int ROOT = 0;

    int runs = DEFAULT_RUNS;
    int valid = 1;
    int width = 0, height = 0, originalChannels = 0;
    unsigned char* rgbImage = nullptr;

    // 2. Only rank 0 validates arguments and reads the image (not timed).
    if (rank == ROOT) {
        if (argc < 3 || argc > 5) {
            std::fprintf(stderr, "Error: wrong number of arguments.\n");
            printUsage(argv[0]);
            valid = 0;
        } else if (argc >= 4 && !parseRuns(argv[3], runs)) {
            std::fprintf(stderr, "Error: invalid runs value. Use 1..%d.\n", MAX_RUNS);
            valid = 0;
        }
        if (valid) {
            rgbImage = stbi_load(argv[1], &width, &height,
                                 &originalChannels, RGB_CHANNELS);
            if (!rgbImage) {
                std::fprintf(stderr, "Error: could not load image '%s' (%s).\n",
                             argv[1], stbi_failure_reason());
                valid = 0;
            } else if (static_cast<long long>(width) * height > INT_MAX / RGB_CHANNELS) {
                // MPI_Scatterv uses int counts and displacements (in bytes here).
                std::fprintf(stderr, "Error: image exceeds MPI int count limit.\n");
                valid = 0;
            }
        }
    }
    // All ranks must take the same error path, avoiding a collective deadlock.
    MPI_Bcast(&valid, 1, MPI_INT, ROOT, MPI_COMM_WORLD);
    if (!valid) {
        if (rank == ROOT) stbi_image_free(rgbImage);
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&width, 1, MPI_INT, ROOT, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, ROOT, MPI_COMM_WORLD);
    MPI_Bcast(&runs, 1, MPI_INT, ROOT, MPI_COMM_WORLD);
    long long numPixels = static_cast<long long>(width) * height;

    // 3. Divide pixels evenly; distribute any remainder to the first ranks.
    // RGB counts/displacements are 3 bytes per pixel, grayscale counts are 1.
    std::vector<int> rgbCounts, rgbDispls, grayCounts, grayDispls;
    int allocationOk = 1, allOk = 0;
    try {
        rgbCounts.resize(numProcesses);
        rgbDispls.resize(numProcesses);
        grayCounts.resize(numProcesses);
        grayDispls.resize(numProcesses);
    } catch (const std::bad_alloc&) {
        allocationOk = 0;
    }
    MPI_Allreduce(&allocationOk, &allOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!allOk) {
        if (rank == ROOT) {
            std::fprintf(stderr, "Error: could not allocate distribution arrays.\n");
            stbi_image_free(rgbImage);
        }
        MPI_Finalize();
        return 1;
    }
    long long base = numPixels / numProcesses;
    long long remainder = numPixels % numProcesses;
    int offset = 0;
    for (int p = 0; p < numProcesses; ++p) {
        grayCounts[p] = static_cast<int>(base + (p < remainder ? 1 : 0));
        grayDispls[p] = offset;
        rgbCounts[p] = grayCounts[p] * RGB_CHANNELS;
        rgbDispls[p] = offset * RGB_CHANNELS;
        offset += grayCounts[p];
    }

    int localPixels = grayCounts[rank];
    // Allocate at least one byte even if this rank receives zero pixels.
    unsigned char* localRGB = new (std::nothrow)
        unsigned char[rgbCounts[rank] > 0 ? rgbCounts[rank] : 1];
    unsigned char* localGray = new (std::nothrow)
        unsigned char[localPixels > 0 ? localPixels : 1];
    allocationOk = (localRGB != nullptr && localGray != nullptr) ? 1 : 0;
    MPI_Allreduce(&allocationOk, &allOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!allOk) {
        if (rank == ROOT) {
            std::fprintf(stderr, "Error: not enough memory for local pixel buffers.\n");
            stbi_image_free(rgbImage);
        }
        delete[] localRGB;
        delete[] localGray;
        MPI_Finalize();
        return 1;
    }

    if (rank == ROOT) {
        std::printf("Image      : %s\n", argv[1]);
        std::printf("Size       : %d x %d (%lld pixels, ratio %s, %d channel(s) in file)\n",
                    width, height, numPixels, aspectRatioText(width, height).c_str(),
                    originalChannels);
        std::printf("Processes  : %d\nRuns       : %d\n", numProcesses, runs);
    }

    // 4. Scatter the RGB pixels once, before the timed conversion.
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    MPI_Scatterv(rgbImage, rgbCounts.data(), rgbDispls.data(), MPI_UNSIGNED_CHAR,
                 localRGB, rgbCounts[rank], MPI_UNSIGNED_CHAR, ROOT, MPI_COMM_WORLD);
    double localScatterMs = (MPI_Wtime() - start) * 1000.0;
    double scatterMs = 0.0;
    MPI_Reduce(&localScatterMs, &scatterMs, 1, MPI_DOUBLE, MPI_MAX, ROOT, MPI_COMM_WORLD);
    if (rank == ROOT) stbi_image_free(rgbImage);

    // 5. Untimed warm-up (same idea as the sequential baseline).
    rgbToGray(localRGB, localGray, localPixels);

    // 6. Time ONLY the local conversions, not communication or file I/O.
    // The slowest process determines the parallel computation time of each run.
    double totalMs = 0.0, bestMs = 0.0;
    for (int run = 1; run <= runs; ++run) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        rgbToGray(localRGB, localGray, localPixels);
        double localMs = (MPI_Wtime() - t0) * 1000.0;
        double elapsedMs = 0.0;
        MPI_Reduce(&localMs, &elapsedMs, 1, MPI_DOUBLE, MPI_MAX, ROOT, MPI_COMM_WORLD);
        if (rank == ROOT) {
            totalMs += elapsedMs;
            if (run == 1 || elapsedMs < bestMs) bestMs = elapsedMs;
            std::printf("  Run %3d  : %10.3f ms\n", run, elapsedMs);
        }
    }
    delete[] localRGB;
    double averageMs = totalMs / runs;

    // 7. Calculate local checksums and sum them into one 64-bit checksum.
    long long localChecksum = computeChecksum(localGray, localPixels);
    long long checksum = 0;
    MPI_Reduce(&localChecksum, &checksum, 1, MPI_LONG_LONG_INT, MPI_SUM,
               ROOT, MPI_COMM_WORLD);

    // 8. Gather the grayscale pieces in their original pixel order.
    unsigned char* grayImage = nullptr;
    allocationOk = 1;
    if (rank == ROOT) {
        grayImage = new (std::nothrow) unsigned char[numPixels];
        if (!grayImage) allocationOk = 0;
    }
    MPI_Bcast(&allocationOk, 1, MPI_INT, ROOT, MPI_COMM_WORLD);
    if (!allocationOk) {
        if (rank == ROOT) std::fprintf(stderr, "Error: not enough memory for output image.\n");
        delete[] localGray;
        MPI_Finalize();
        return 1;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();
    MPI_Gatherv(localGray, localPixels, MPI_UNSIGNED_CHAR,
                grayImage, grayCounts.data(), grayDispls.data(), MPI_UNSIGNED_CHAR,
                ROOT, MPI_COMM_WORLD);
    double localGatherMs = (MPI_Wtime() - start) * 1000.0;
    double gatherMs = 0.0;
    MPI_Reduce(&localGatherMs, &gatherMs, 1, MPI_DOUBLE, MPI_MAX, ROOT, MPI_COMM_WORLD);
    delete[] localGray;

    // 9. Only rank 0 writes the image and CSV (not timed).
    int exitCode = 0;
    if (rank == ROOT) {
        std::printf("Average    : %.3f ms\nBest       : %.3f ms\n", averageMs, bestMs);
        std::printf("Scatter    : %.3f ms (once, excluded from conversion time)\n", scatterMs);
        std::printf("Gather     : %.3f ms (once, excluded from conversion time)\n", gatherMs);
        std::printf("Checksum   : %lld\n", checksum);
        if (!stbi_write_png(argv[2], width, height, GRAY_CHANNELS, grayImage,
                            width * GRAY_CHANNELS)) {
            std::fprintf(stderr, "Error: could not save output image '%s'.\n", argv[2]);
            exitCode = 1;
        } else {
            std::printf("Saved      : %s\n", argv[2]);
        }
        if (exitCode == 0 && argc == 5) {
            std::FILE* csvFile = std::fopen(argv[4], "a");
            if (!csvFile) {
                std::fprintf(stderr, "Error: could not open results file '%s'.\n", argv[4]);
                exitCode = 1;
            } else {
                int written = std::fprintf(csvFile, "%d,%d,%s,%lld,%.3f,%.3f,%lld\n",
                    width, height, aspectRatioText(width, height).c_str(),
                    numPixels, averageMs, bestMs, checksum);
                int closed = std::fclose(csvFile);
                if (written < 0 || closed != 0) {
                    std::fprintf(stderr, "Error: could not write results file '%s'.\n", argv[4]);
                    exitCode = 1;
                }
            }
        }
        delete[] grayImage;
    }
    MPI_Bcast(&exitCode, 1, MPI_INT, ROOT, MPI_COMM_WORLD);
    MPI_Finalize();
    return exitCode;
}
