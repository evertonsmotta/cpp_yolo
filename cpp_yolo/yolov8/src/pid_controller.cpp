// File: src/pid_controller.cpp
#include "jetracer/pid_controller.hpp"
#include "jetracer/computer_vision.hpp"
#include <algorithm>
#include <experimental/filesystem>
#include <filesystem>

namespace fs = std::experimental::filesystem;

namespace jetracer::pid
{
	constexpr float Kp = 1.2f; // 1.5, 1.0f, 1.3f 2.0f
	constexpr float Ki = 0.0f; // 0.1, 0.1f, 0.0f
	constexpr float Kd = 0.2f; // 0.2, 0.2f, 0.2f 0.3f
	constexpr float MAX_ANGLE = 140.0f;
	constexpr float displacement_cm = 21.0f;

	constexpr int HISTORY_SIZE = 5;
	constexpr float ERROR_STABILITY_THRESHOLD = 3.0f; // graus
	constexpr float ANGLE_CHANGE_THRESHOLD = 10.0f;	  // graus

	std::deque<float> angle_history;
	float previous_error = 0.0f;
	float last_output = 0.0f;

	float smoothSteeringDecision(float current_angle, float current_error)
	{
		const float ANGLE_STEP = 4.0f;		 // passo máximo por iteração
		const float ERROR_THRESHOLD = 15.0f; // erro que permite resposta mais agressiva

		float target_angle = current_error;

		// Se o erro for pequeno, suaviza com passo limitado
		if (std::abs(current_error) < ERROR_THRESHOLD)
		{
			if (target_angle > current_angle + ANGLE_STEP)
				target_angle = current_angle + ANGLE_STEP;
			else if (target_angle < current_angle - ANGLE_STEP)
				target_angle = current_angle - ANGLE_STEP;
		}

		// Se erro for grande, aplica diretamente (ou limite mais alto)
		else
		{
			const float MAX_STEP = 30.0f;
			if (target_angle > current_angle + MAX_STEP)
				target_angle = current_angle + MAX_STEP;
			else if (target_angle < current_angle - MAX_STEP)
				target_angle = current_angle - MAX_STEP;
		}

		return std::clamp(target_angle, -MAX_ANGLE, MAX_ANGLE);
	}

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

		cv::Mat frame;
		cv::threshold(original_frame, frame, 100, 255, cv::THRESH_BINARY); // Ajuste do threshold

		// Criar pasta para debug, se necessário
		std::filesystem::create_directories("debug_bin");
		static int debug_id = 0;

		// Salvar imagem após threshold
		cv::imwrite("debug_bin/bin_thresh_" + std::to_string(debug_id) + ".png", frame);

		// Remoção de ruído com kernel menor
		cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
		cv::morphologyEx(frame, frame, cv::MORPH_OPEN, kernel);
		cv::morphologyEx(frame, frame, cv::MORPH_CLOSE, kernel);

		// Salvar imagem após morfologia
		cv::imwrite("debug_bin/bin_morph_" + std::to_string(debug_id) + ".png", frame);

		// Remoção de contornos pequenos
		std::vector<std::vector<cv::Point>> contours;
		cv::findContours(frame, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
		for (const auto &c : contours)
			if (cv::contourArea(c) < 100)
				cv::drawContours(frame, std::vector<std::vector<cv::Point>>{c}, -1, 0, -1);

		// Salvar imagem final após limpeza
		cv::imwrite("debug_bin/bin_final_" + std::to_string(debug_id) + ".png", frame);

		// Visualização opcional dos contornos
		cv::Mat contornos_vis;
		cv::cvtColor(frame, contornos_vis, cv::COLOR_GRAY2BGR);
		cv::drawContours(contornos_vis, contours, -1, cv::Scalar(0, 0, 255), 1);
		cv::imwrite("debug_bin/contornos_" + std::to_string(debug_id++) + ".png", contornos_vis);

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
		std::string txt_lane;
		if (left.empty() && right.empty())
		{
			status = "none";
			txt_lane = "none";
		}
		else
		{
			if (!left.empty())
			{
				status += "left";
				txt_lane += "left ";
			}
			if (!right.empty())
			{
				status += "right";
				txt_lane += "right";
			}
			status = "Lane detected: " + status;
			txt_lane = "Lane detected: " + txt_lane;
		}

		float center_track = jetracer::vision::calculateTrackCenter(left, right, y_ref, 21.0f, scale, frame);
		float lateral_error = image_center - center_track;
		float error = lateral_error * scale;

		float raw_pid_angle = -PIDapply(error, 0.1f, pid_state);
		float pid_angle = smoothSteeringDecision(raw_pid_angle, error);

		std::cout << "Lateral error: " << error << " degrees" << std::endl;
		std::cout << "PID correction: " << pid_angle << " degrees" << std::endl;

		cv::Mat overlay;
		cv::cvtColor(frame, overlay, cv::COLOR_GRAY2BGR);

		float fps = 0.0f; // valor fictício; só para completar argumentos

		jetracer::vision::draw_overlay(overlay, error, pid_angle, txt_lane, image_center, center_track, y_ref, fps, left, right);

		// (Opcional) salvar overlay visual:
		// cv::imwrite("debug_bin/overlay_" + base_name + ".png", overlay);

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
		float raw_pid_angle = -PIDapply(error, 0.1f, pid_state);
		float pid_angle = smoothSteeringDecision(raw_pid_angle, error);

		std::string txt_lane;
		if (!left.empty())
			txt_lane += "left ";
		if (!right.empty())
			txt_lane += "right";
		if (txt_lane.empty())
			txt_lane = "none";
		txt_lane = "Lane detected: " + txt_lane;

		// jetracer::vision::draw_overlay(overlay, error, pid_angle, txt_lane, image_center, center_track, y_ref);

		jetracer::vision::draw_overlay(overlay, error, pid_angle, txt_lane, image_center, center_track, y_ref, fps, left, right);

		return {pid_angle, overlay};
	}

} // namespace jetracer::pid
