#pragma once
#include "config.h"
#include "postprocess.h"
#include "utils.h"
#include <opencv2/core.hpp>
#include <vector>

cv::Mat generate_lane_mask_gpu(const float *proto, int proto_size, const std::vector<Detection> &dets);
