#ifndef COMPUTER_VISION_HPP
#define COMPUTER_VISION_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <vector>
#include <string>

namespace jetracer::vision
{
	// Constantes para dimensões da imagem e memória compartilhada
	constexpr int WIDTH = 320;
	constexpr int HEIGHT = 320;
	constexpr int SIZE = WIDTH * HEIGHT;

	float getXAtY(float y, float y0, float x0, float vx, float vy);

	bool extractLanePoints(const cv::Mat &frame,
						   float image_center,
						   float &y_ref,
						   std::vector<cv::Point> &left_point,
						   std::vector<cv::Point> &right_point);

	float calculateTrackCenter(const std::vector<cv::Point> &left,
							   const std::vector<cv::Point> &right,
							   float y_ref,
							   float displacement_cm,
							   float scale,
							   cv::Mat &frame);

	void draw_overlay(cv::Mat &frame, float erro, float pid, const std::string &txt_lane,
				  float image_center, float center_track, float y_ref, float fps);

	cv::cuda::GpuMat clean_lane_mask_cuda_full(const cv::cuda::GpuMat &gpu_input_mask, int area_threshold = 100);

} // namespace jetracer::vision

#endif // COMPUTER_VISION_HPP
