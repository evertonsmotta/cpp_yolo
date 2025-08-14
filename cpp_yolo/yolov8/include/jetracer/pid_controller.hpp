#ifndef PID_CONTROLLER_HPP
#define PID_CONTROLLER_HPP

#include <opencv2/opencv.hpp>
#include <string>

namespace jetracer::pid
{
	struct PIDStatus
	{
		float integral_error = 0.0f;
		float previous_error = 0.0f;
	};
	float PIDapply(float error, float dt, PIDStatus &status);
	float PIDexecute(const cv::Mat &original_frame, const std::string &base_name);
	std::pair<float, cv::Mat> PIDexecute(const cv::Mat &original_frame, int fps);
	float PIDexecute_fast(const cv::Mat &binary_mask);
	float smoothSteeringDecision(float current_angle, float current_error);

} // namespace jetracer::pid

#endif // PID_CONTROLLER_HPP
