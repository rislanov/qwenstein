#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const size_t bytes = argc == 2 ? std::strtoull(argv[1], nullptr, 10) : 640ULL << 20;
    if (!bytes) return 1;
    void* memory = nullptr;
    if (cudaMalloc(&memory, bytes) != cudaSuccess) return 2;
    size_t available, total;
    const bool ready = cudaMemset(memory, 0, bytes) == cudaSuccess &&
        cudaDeviceSynchronize() == cudaSuccess && cudaMemGetInfo(&available, &total) == cudaSuccess;
    if (ready) {
        std::printf("%zu\n", available);
        std::fflush(stdout);
        std::getchar();
    }
    const auto freed = cudaFree(memory);
    return ready && freed == cudaSuccess ? 0 : 3;
}
