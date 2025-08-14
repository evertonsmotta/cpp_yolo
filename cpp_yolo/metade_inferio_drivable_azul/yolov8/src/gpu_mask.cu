#include "config.h"
#include "postprocess.h"
#include "utils.h"
#include "jetracer/gpu_mask.hpp"
#include "cuda_utils.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>

__global__ void fuse_mask_kernel(const float *proto, const float *weights, float *mask, int h, int w)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float val = 0.0f;
    for (int i = 0; i < 32; ++i)
        val += weights[i] * proto[i * h * w + y * w + x];

    val = 1.0f / (1.0f + expf(-val));
    mask[y * w + x] = val;
}

cv::Mat generate_lane_mask_gpu(const float *proto, int proto_size, const std::vector<Detection> &dets)
{
    const int h = kInputH / 4;
    const int w = kInputW / 4;
    const int mask_size = h * w;
    cv::Mat final_mask = cv::Mat::zeros(kInputH, kInputW, CV_8UC1);

    float *d_proto = nullptr, *d_weights = nullptr, *d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_proto, sizeof(float) * proto_size));
    CUDA_CHECK(cudaMemcpy(d_proto, proto, sizeof(float) * proto_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_mask, sizeof(float) * mask_size));
    CUDA_CHECK(cudaMemset(d_mask, 0, sizeof(float) * mask_size));
    CUDA_CHECK(cudaMalloc(&d_weights, sizeof(float) * 32));

    for (const auto &det : dets) {
        CUDA_CHECK(cudaMemcpy(d_weights, det.mask, sizeof(float) * 32, cudaMemcpyHostToDevice));

        dim3 threads(16, 16);
        dim3 blocks((w + threads.x - 1) / threads.x, (h + threads.y - 1) / threads.y);
        fuse_mask_kernel<<<blocks, threads>>>(d_proto, d_weights, d_mask, h, w);
        cudaDeviceSynchronize();

        std::vector<float> host_mask(mask_size);
        CUDA_CHECK(cudaMemcpy(host_mask.data(), d_mask, sizeof(float) * mask_size, cudaMemcpyDeviceToHost));
        cv::Mat mask(h, w, CV_32FC1, host_mask.data());
        cv::Mat bin, resized;
        cv::threshold(mask, bin, 0.5, 255.0, cv::THRESH_BINARY);
        bin.convertTo(bin, CV_8UC1);
        cv::resize(bin, resized, final_mask.size());
        cv::bitwise_or(final_mask, resized, final_mask);
    }

    cudaFree(d_proto);
    cudaFree(d_weights);
    cudaFree(d_mask);
    return final_mask;
}
