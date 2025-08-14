#include "jetracer/pid_controller.hpp"
#include "jetracer/computer_vision.hpp"
#include <algorithm>
#include <experimental/filesystem>

namespace fs = std::experimental::filesystem;

namespace jetracer::pid
{
	constexpr float Kp = 2.0f; // 1.5, 1.0f, 1.3f
	constexpr float Ki = 0.0f; // 0.1, 0.1f, 0.0f
	constexpr float Kd = 0.3f; // 0.2, 0.2f, 0.2f
	constexpr float MAX_ANGLE = 140.0f;
	constexpr float displacement_cm = 21.0f;

	float PIDapply(float error, float dt, PIDStatus &status)
	{
		status.integral_error += error * dt;
		float derivative = (error - status.previous_error) / dt;
		status.previous_error = error;

		float output = Kp * error + Ki * status.integral_error + Kd * derivative;
		return std::clamp(output, -MAX_ANGLE, MAX_ANGLE);
	}

	float PIDexecute(const cv::Mat &original_frame, const std::string &base_name)
	{
		if (original_frame.empty() || original_frame.channels() != 1)
		{
			std::cerr << "Invalid input image." << std::endl;
			return 0.0f;
		}

		cv::Mat frame = original_frame.clone();
		const float image_center = frame.cols / 2.0f;
		const float scale = 40.0f / (frame.cols / 2);

		PIDStatus pid_state;
		std::vector<cv::Point> left, right;
		float y_ref = -1.0f;

		bool found = jetracer::vision::extractLanePoints(frame, image_center, y_ref, left, right);
		if (!found)
		{
			std::cerr << "No lane detected." << std::endl;
			return 0.0f;
		}

		std::string status;
		if (left.empty() && right.empty())
			status = "none";
		else
		{
			if (!left.empty())
				status += "left";
			if (!right.empty())
				status += "right";
			status = "Lane detected: " + status;
		}

		float center_track = jetracer::vision::calculateTrackCenter(left, right, y_ref, displacement_cm, scale, frame);
		float lateral_error = image_center - center_track;
		float error = lateral_error * scale;
		float pid_angle = -PIDapply(error, 0.1f, pid_state);

		std::cout << "Lateral error: " << error << " degrees" << std::endl;
		std::cout << "PID correction: " << pid_angle << " degrees" << std::endl;

		// jetracer::vision::draw_overlay(overlay, error, pid_angle, txt_lane, image_center, center_track, y_ref, fps);

		//fs::create_directories("outputs/info");
		// cv::imwrite("outputs/info/info_" + base_name + ".png", frame);
		//  cv::imshow("Image with PID", frame);

		return pid_angle;
	}

	std::pair<float, cv::Mat> PIDexecute(const cv::Mat &original_frame, int fps)
	{
		if (original_frame.empty() || original_frame.channels() != 1 && original_frame.channels() != 3)
		{
			std::cerr << "Invalid input image." << std::endl;
			return {0.0f, cv::Mat()};
		}

		cv::Mat frame;
		if (original_frame.channels() == 3)
			cv::cvtColor(original_frame, frame, cv::COLOR_BGR2GRAY);
		else
			frame = original_frame.clone();

		cv::Mat overlay;
		cv::cvtColor(frame, overlay, cv::COLOR_GRAY2BGR);

		const float image_center = frame.cols / 2.0f;
		const float scale = 40.0f / (frame.cols / 2);
		PIDStatus pid_state;

		std::vector<cv::Point> left, right;
		float y_ref = -1.0f;
		bool found = jetracer::vision::extractLanePoints(frame, image_center, y_ref, left, right);

		if (!found)
		{
			std::cerr << "No lane detected." << std::endl;
			return {0.0f, overlay};
		}

		float center_track = jetracer::vision::calculateTrackCenter(left, right, y_ref, 21.0f, scale, overlay);
		float lateral_error = image_center - center_track;
		float error = lateral_error * scale;
		float pid_angle = -PIDapply(error, 0.1f, pid_state);

		std::string txt_lane;
		if (!left.empty())
			txt_lane += "left ";
		if (!right.empty())
			txt_lane += "right";
		if (txt_lane.empty())
			txt_lane = "none";
		txt_lane = "Lane detected: " + txt_lane;

		// jetracer::vision::draw_overlay(overlay, error, pid_angle, txt_lane, image_center, center_track, y_ref);

		jetracer::vision::draw_overlay(overlay, error, pid_angle, txt_lane, image_center, center_track, y_ref, fps);


		return {pid_angle, overlay};
	}

} // namespace jetracer::pid
