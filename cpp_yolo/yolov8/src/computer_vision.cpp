// File: src/computer_vision.cpp
#include "jetracer/computer_vision.hpp"
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <limits>
#include <filesystem>

namespace jetracer::vision
{
	constexpr int roi_numbers_in_frame = 3;

	cv::Mat gerar_trapezio_dinamico_from_detections(cv::Size img_size, const std::vector<Detection> &lane_detections)
	{
		cv::Mat mask = cv::Mat::zeros(img_size, CV_8UC1);
		std::vector<cv::Point> lane_centers;

		for (const auto &det : lane_detections)
		{
			float cx = det.bbox[0];
			float cy = det.bbox[1];
			cv::Point center(static_cast<int>(cx), static_cast<int>(cy));
			lane_centers.push_back(center);
		}

		if (lane_centers.size() == 2)
		{
			cv::Point p1 = lane_centers[0];
			cv::Point p2 = lane_centers[1];
			if (p1.x > p2.x)
				std::swap(p1, p2);

			cv::Point top_left(p1.x, p1.y - 40);
			cv::Point top_right(p2.x, p2.y - 40);
			cv::Point bottom_right(p2.x, p2.y + 40);
			cv::Point bottom_left(p1.x, p1.y + 40);

			std::vector<cv::Point> trapezio = {top_left, top_right, bottom_right, bottom_left};
			cv::fillConvexPoly(mask, trapezio, cv::Scalar(255));
		}
		else if (lane_centers.size() == 1)
		{
			cv::Point centro = lane_centers[0];
			bool is_left = centro.x < img_size.width / 2;
			cv::Point top_lane(centro.x, centro.y - 40);
			cv::Point bottom_lane(centro.x, centro.y + 40);

			cv::Point top_img = is_left ? cv::Point(0, top_lane.y) : cv::Point(img_size.width - 1, top_lane.y);
			cv::Point bottom_img = is_left ? cv::Point(0, bottom_lane.y) : cv::Point(img_size.width - 1, bottom_lane.y);

			std::vector<cv::Point> trapezio = {top_lane, top_img, bottom_img, bottom_lane};
			cv::fillConvexPoly(mask, trapezio, cv::Scalar(255));
		}
		else
		{
			mask.setTo(0);
		}

		return mask;
	}

	cv::Mat create_dynamic_drivable_mask(int width, int height,
										 const std::vector<cv::Point> &left_lane,
										 const std::vector<cv::Point> &right_lane)
	{
		cv::Mat mask = cv::Mat::zeros(height, width, CV_8UC1);

		if (!left_lane.empty() && !right_lane.empty())
		{
			// Pega extremos das lanes
			cv::Point left_top = *std::min_element(left_lane.begin(), left_lane.end(), [](auto &a, auto &b)
												   { return a.y < b.y; });
			cv::Point left_bottom = *std::max_element(left_lane.begin(), left_lane.end(), [](auto &a, auto &b)
													  { return a.y < b.y; });
			cv::Point right_top = *std::min_element(right_lane.begin(), right_lane.end(), [](auto &a, auto &b)
													{ return a.y < b.y; });
			cv::Point right_bottom = *std::max_element(right_lane.begin(), right_lane.end(), [](auto &a, auto &b)
													   { return a.y < b.y; });

			std::vector<cv::Point> polygon = {left_top, right_top, right_bottom, left_bottom};
			cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
		}
		else if (!right_lane.empty())
		{
			cv::Point top = *std::min_element(right_lane.begin(), right_lane.end(), [](auto &a, auto &b)
											  { return a.y < b.y; });
			cv::Point bottom = *std::max_element(right_lane.begin(), right_lane.end(), [](auto &a, auto &b)
												 { return a.y < b.y; });

			std::vector<cv::Point> polygon = {
				cv::Point(0, top.y),
				top,
				bottom,
				cv::Point(0, bottom.y)};
			cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
		}
		else if (!left_lane.empty())
		{
			cv::Point top = *std::min_element(left_lane.begin(), left_lane.end(), [](auto &a, auto &b)
											  { return a.y < b.y; });
			cv::Point bottom = *std::max_element(left_lane.begin(), left_lane.end(), [](auto &a, auto &b)
												 { return a.y < b.y; });

			std::vector<cv::Point> polygon = {
				top,
				cv::Point(width - 1, top.y),
				cv::Point(width - 1, bottom.y),
				bottom};
			cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
		}

		return mask;
	}

	float getXAtY(float y, float y0, float x0, float vx, float vy)
	{
		return x0 + (y - y0) * (vx / vy);
	}

	void draw_overlay(cv::Mat &frame, float erro, float pid, const std::string &txt_lane,
					  float image_center, float center_track, float y_ref, float fps,
					  const std::vector<cv::Point> &left, const std::vector<cv::Point> &right)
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

		// === Desenhar pontos detectados ===
		for (const auto &pt : left)
			cv::circle(frame, pt, 2, cv::Scalar(0, 255, 0), -1); // verde

		for (const auto &pt : right)
			cv::circle(frame, pt, 2, cv::Scalar(0, 255, 255), -1); // amarelo

		// === Desenhar linhas ajustadas com fitLine ===
		if (left.size() >= 2)
		{
			cv::Vec4f l;
			cv::fitLine(left, l, cv::DIST_L2, 0, 0.01, 0.01);
			float vx = l[0], vy = l[1], x0 = l[2], y0 = l[3];

			for (int y = 0; y < frame.rows; y += 10)
			{
				int x = static_cast<int>(x0 + (y - y0) * vx / vy);
				if (x >= 0 && x < frame.cols)
					cv::circle(frame, {x, y}, 1, cv::Scalar(255, 0, 0), -1); // azul
			}
		}

		if (right.size() >= 2)
		{
			cv::Vec4f l;
			cv::fitLine(right, l, cv::DIST_L2, 0, 0.01, 0.01);
			float vx = l[0], vy = l[1], x0 = l[2], y0 = l[3];

			for (int y = 0; y < frame.rows; y += 10)
			{
				int x = static_cast<int>(x0 + (y - y0) * vx / vy);
				if (x >= 0 && x < frame.cols)
					cv::circle(frame, {x, y}, 1, cv::Scalar(0, 0, 255), -1); // vermelho
			}
		}
	}

	bool extractLanePoints(const cv::Mat &frame, float image_center, float &y_ref, std::vector<cv::Point> &left_point, std::vector<cv::Point> &right_point)
	{
		cv::Mat roi = frame.clone();
		int roi_y = 0;
		int roi_height = frame.rows;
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

			std::cout << "[DEBUG] Contorno com " << c.size() << " pontos" << std::endl;
			std::cout << "[DEBUG] Ângulo da linha: " << angle << "°" << std::endl;

			// Ignorar linhas horizontais e quase verticais
			if (std::abs(angle) < 15.0f || std::abs(angle) > 85.0f)
				continue;

			// Rejeitar linhas curtas (horizontal “blobs”)
			cv::Rect bbox = cv::boundingRect(c);
			// if (bbox.width > bbox.height * 2.5) // muito achatado
			// continue;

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
		cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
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
