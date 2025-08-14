#include "jetracer/computer_vision.hpp"
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <limits>

namespace jetracer::vision
{
	constexpr int roi_numbers_in_frame = 3;

	float getXAtY(float y, float y0, float x0, float vx, float vy)
	{
		return x0 + (y - y0) * (vx / vy);
	}

	void draw_overlay(cv::Mat &frame, float erro, float pid, const std::string &txt_lane,
					  float image_center, float center_track, float y_ref, float fps)
	{
		// === Desenho de guias de referência ===
		cv::line(frame, {int(image_center), int(y_ref)}, {int(image_center), frame.rows}, {0, 150, 0}, 2);
		cv::line(frame, {int(center_track), int(y_ref)}, {int(center_track), frame.rows}, {200, 200, 200}, 2);
		cv::line(frame, {0, int(y_ref)}, {frame.cols, int(y_ref)}, {255, 255, 255}, 1);
		cv::circle(frame, {int(center_track), int(y_ref)}, 5, {255, 0, 0}, -1);

		// === Textos formatados ===
		char buffer[100];
		std::snprintf(buffer, sizeof(buffer), "FPS: %.2f", fps);
		std::string txt_fps(buffer);

		std::snprintf(buffer, sizeof(buffer), "Lateral error: %.2f deg", erro);
		std::string txt_erro(buffer);

		std::snprintf(buffer, sizeof(buffer), "PID correction: %.2f deg", pid);
		std::string txt_pid(buffer);

		// === Posição e layout do HUD ===
		int x = 10;
		int y = 10;
		int line_spacing = 30;
		int padding = 10;
		int box_width = 330;
		int box_height = 4 * line_spacing + padding;

		// === Caixa de fundo ===
		cv::rectangle(frame, cv::Point(x - padding, y - padding),
					  cv::Point(x - padding + box_width, y - padding + box_height),
					  cv::Scalar(40, 40, 40), cv::FILLED);
		cv::rectangle(frame, cv::Point(x - padding, y - padding),
					  cv::Point(x - padding + box_width, y - padding + box_height),
					  cv::Scalar(255, 255, 255), 1);

		// === Desenho dos textos ===
		cv::putText(frame, txt_fps, cv::Point(x, y + line_spacing * 1),
					cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 2);
		cv::putText(frame, txt_erro, cv::Point(x, y + line_spacing * 2),
					cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 2);
		cv::putText(frame, txt_pid, cv::Point(x, y + line_spacing * 3),
					cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 255}, 2);
		cv::putText(frame, txt_lane, cv::Point(x, y + line_spacing * 4),
					cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 200, 200}, 2);
	}

	bool extractLanePoints(const cv::Mat &frame, float image_center, float &y_ref, std::vector<cv::Point> &left_point, std::vector<cv::Point> &right_point)
	{
		int height = frame.rows;
		int roi_y = height / 3;
		int roi_height = height / 3;
		y_ref = roi_y + roi_height / 2;

		cv::Mat roi = frame(cv::Rect(0, roi_y, frame.cols, roi_height)).clone();
		std::vector<std::vector<cv::Point>> contours;
		cv::findContours(roi, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

		float best_left = std::numeric_limits<float>::max();
		float best_right = std::numeric_limits<float>::max();
		cv::Point2f center_left, center_right;

		for (const auto &c : contours)
		{
			if (c.size() < 5)
				continue;

			cv::Vec4f line;
			cv::fitLine(c, line, cv::DIST_L2, 0, 0.01, 0.01);
			float vx = line[0], vy = line[1], x0 = line[2], y0 = line[3];

			// Cálculo do ângulo da linha
			float angle = std::atan2(vy, vx) * 180.0f / CV_PI;

			// Ignorar linhas horizontais e quase verticais
			if (std::abs(angle) < 25.0f || std::abs(angle) > 70.0f)
				continue;

			// Rejeitar linhas curtas (horizontal “blobs”)
			cv::Rect bbox = cv::boundingRect(c);
			if (bbox.width > bbox.height * 2.5) // muito achatado
				continue;

			// Avaliar distância em relação ao centro da imagem
			float dist = std::abs(x0 - image_center);

			if (angle < 0 && dist < best_left)
			{
				best_left = dist;
				center_left = {x0, y0 + roi_y};
			}
			else if (angle > 0 && dist < best_right)
			{
				best_right = dist;
				center_right = {x0, y0 + roi_y};
			}
		}

		// Usar múltiplos pontos para cada faixa
		if (best_left < std::numeric_limits<float>::max())
			for (int dy = 0; dy < 30; dy += 5)
				left_point.push_back({int(center_left.x), int(center_left.y + dy)});

		if (best_right < std::numeric_limits<float>::max())
			for (int dy = 0; dy < 30; dy += 5)
				right_point.push_back({int(center_right.x), int(center_right.y + dy)});

		return (!left_point.empty() || !right_point.empty());
	}

	float calculateTrackCenter(const std::vector<cv::Point> &left, const std::vector<cv::Point> &right,
							   float y_ref, float displacement_cm, float scale, cv::Mat &frame)
	{
		// Kalman com 2 estados (posição e velocidade) e 1 medida (posição)
		static cv::KalmanFilter kf(2, 1, 0);
		static bool initialized = false;

		if (!initialized)
		{
			// Estado: [posição, velocidade]
			kf.transitionMatrix = (cv::Mat_<float>(2, 2) << 1, 1,
								   0, 1);
			kf.measurementMatrix = (cv::Mat_<float>(1, 2) << 1, 0);
			cv::setIdentity(kf.processNoiseCov, cv::Scalar(1e-1)); // 1e-2
			cv::setIdentity(kf.measurementNoiseCov, cv::Scalar(1e-1));
			cv::setIdentity(kf.errorCovPost, cv::Scalar(1));
			kf.statePost = (cv::Mat_<float>(2, 1) << 0, 0);
			initialized = true;
		}

		float current_center = -1.0f;

		if (!left.empty() && !right.empty())
		{
			cv::Vec4f l1, l2;
			cv::fitLine(left, l1, cv::DIST_L2, 0, 0.01, 0.01);
			cv::fitLine(right, l2, cv::DIST_L2, 0, 0.01, 0.01);
			float x_left = getXAtY(y_ref, l1[3], l1[2], l1[0], l1[1]);
			float x_right = getXAtY(y_ref, l2[3], l2[2], l2[0], l2[1]);
			cv::circle(frame, {int(x_left), int(y_ref)}, 4, {200, 255, 200}, -1);
			cv::circle(frame, {int(x_right), int(y_ref)}, 4, {200, 100, 255}, -1);
			current_center = (x_left + x_right) / 2.0f;
		}
		else if (!right.empty())
		{
			cv::Vec4f l2;
			cv::fitLine(right, l2, cv::DIST_L2, 0, 0.01, 0.01);
			float x_right = getXAtY(y_ref, l2[3], l2[2], l2[0], l2[1]);
			cv::circle(frame, {int(x_right), int(y_ref)}, 4, {200, 100, 255}, -1);
			current_center = x_right - (displacement_cm / scale);
		}
		else if (!left.empty())
		{
			cv::Vec4f l1;
			cv::fitLine(left, l1, cv::DIST_L2, 0, 0.01, 0.01);
			float x_left = getXAtY(y_ref, l1[3], l1[2], l1[0], l1[1]);
			cv::circle(frame, {int(x_left), int(y_ref)}, 4, {200, 255, 200}, -1);
			current_center = x_left + (displacement_cm / scale);
		}

		// Etapa de predição
		cv::Mat prediction = kf.predict();

		if (current_center >= 0.0f)
		{
			// Atualizar com medida real
			cv::Mat measurement = (cv::Mat_<float>(1, 1) << current_center);
			cv::Mat estimated = kf.correct(measurement);
			return estimated.at<float>(0);
		}
		else
		{
			// Sem medição, retorna a predição
			return prediction.at<float>(0);
		}
	}

	cv::cuda::GpuMat clean_lane_mask_cuda_full(const cv::cuda::GpuMat &gpu_input_mask, int area_threshold)
	{
		if (gpu_input_mask.empty())
			return gpu_input_mask;

		// === Threshold na CPU ===
		cv::Mat temp_cpu;
		gpu_input_mask.download(temp_cpu);
		cv::threshold(temp_cpu, temp_cpu, 127, 255, cv::THRESH_BINARY);
		cv::cuda::GpuMat gpu_bin;
		gpu_bin.upload(temp_cpu);

		// === Morfologia com CUDA ===
		cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
		auto morph_open = cv::cuda::createMorphologyFilter(cv::MORPH_OPEN, gpu_bin.type(), kernel);
		auto morph_close = cv::cuda::createMorphologyFilter(cv::MORPH_CLOSE, gpu_bin.type(), kernel);

		cv::cuda::GpuMat gpu_morph;
		morph_open->apply(gpu_bin, gpu_morph);
		morph_close->apply(gpu_morph, gpu_morph);

		// === Contornos pequenos na CPU ===
		cv::Mat mask_cpu;
		gpu_morph.download(mask_cpu);

		std::vector<std::vector<cv::Point>> contours;
		cv::findContours(mask_cpu, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

		for (const auto &c : contours)
			if (cv::contourArea(c) < area_threshold)
				cv::drawContours(mask_cpu, std::vector<std::vector<cv::Point>>{c}, -1, 0, -1);

		cv::cuda::GpuMat gpu_cleaned;
		gpu_cleaned.upload(mask_cpu);
		return gpu_cleaned;
	}

} // namespace jetracer::vision
