// #include "cuda_utils.h"
// #include "model.h"
// #include "config.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "logging.h"
// #include "utils.h"
// #include "jetracer/pid_controller.hpp"
// #include "jetracer/jetracer.hpp"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include "jetracer/gpu_mask.hpp"
// #include <opencv2/opencv.hpp>
// #include <opencv2/cudaimgproc.hpp>
// #include <opencv2/cudawarping.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <filesystem>
// #include <csignal>
// #include <iostream>
// #include <vector>
// #include <chrono>
// #include <cmath>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// jetracer::control::JetRacer *jetracer_ptr = nullptr;

// void signal_handler(int)
// {
// 	std::cout << "\n[!] Ctrl+C detected. Stopping the JetRacer..." << std::endl;
// 	if (jetracer_ptr)
// 		jetracer_ptr->stop();
// 	std::_Exit(0);
// }

// float calcular_velocidade_dinamica(int angulo)
// {
// 	float abs_angle = std::abs(angulo);

// 	if (abs_angle < 10)
// 		return 23.0f;  // reta

// 	if (abs_angle < 25)
// 		return 24.0f;  // curva moderada

// 	if (abs_angle < 40)
// 		return 30.0f;  // curva fechada

// 	return 33.0f;       // curva muito fechada
// }

// int main()
// {
// 	std::cout << "=== YOLOv8 Segmentation + PID + Stream ===" << std::endl;

// 	fs::create_directories("outputs/lanes/");
// 	fs::create_directories("outputs/drivable/");
// 	fs::create_directories("outputs/roi_debug/");

// 	try
// 	{
// 		jetracer::control::JetRacer jetracer(0x40, 0x60);
// 		jetracer_ptr = &jetracer;
// 		signal(SIGINT, signal_handler);
// 		jetracer.start();

// 		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
// 		std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
// 		std::string cuda_post_process = "c";
// 		cudaSetDevice(kGpuId);

// 		IRuntime *runtime = nullptr;
// 		ICudaEngine *engine = nullptr;
// 		IExecutionContext *context = nullptr;
// 		deserialize_engine(engine_name, &runtime, &engine, &context);

// 		cudaStream_t stream;
// 		CUDA_CHECK(cudaStreamCreate(&stream));
// 		cuda_preprocess_init(kMaxInputImageSize);

// 		float *device_buffers[3], *output_buffer_host = nullptr, *output_seg_buffer_host = nullptr;
// 		float *decode_ptr_host = nullptr, *decode_ptr_device = nullptr;

// 		std::unordered_map<int, std::string> labels_map;
// 		read_labels(labels_filename, labels_map);
// 		assert(kNumClass == labels_map.size());

// 		prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
// 					   &output_buffer_host, &output_seg_buffer_host,
// 					   &decode_ptr_host, &decode_ptr_device, cuda_post_process);

// 		std::string pipeline =
// 			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
// 			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
// 		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
// 		if (!cap.isOpened())
// 		{
// 			std::cerr << "[ERROR] Failed to open camera." << std::endl;
// 			return 1;
// 		}

// 		cv::VideoWriter writer(
// 			"appsrc ! videoconvert ! x264enc tune=zerolatency bitrate=500 speed-preset=superfast ! "
// 			"rtph264pay ! udpsink host=100.124.102.80 port=5000 sync=false",
// 			cv::CAP_GSTREAMER, 0, 30, cv::Size(960, 160), true);
// 		if (!writer.isOpened())
// 		{
// 			std::cerr << "[ERROR] Failed to open GStreamer VideoWriter (UDP)." << std::endl;
// 			return 1;
// 		}

// 		cv::Mat frame;
// 		cv::cuda::GpuMat gpu_frame, gpu_resized;
// 		int frame_id = 0;
// 		bool obstrucao_detectada = false;
// 		bool modo_emergencia = false;
// 		static int last_speed = -999;

// 		while (true)
// 		{
// 			auto t_start = std::chrono::high_resolution_clock::now();

// 			cap >> frame;
// 			if (frame.empty())
// 				break;

// 			gpu_frame.upload(frame);
// 			cv::cuda::resize(gpu_frame, gpu_resized, cv::Size(320, 320));
// 			cv::Mat resized;
// 			gpu_resized.download(resized);
// 			std::vector<cv::Mat> img_batch = {resized};
// 			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

// 			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
// 				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

// 			std::vector<std::vector<Detection>> res_batch;
// 			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
// 			auto &res = res_batch[0];

// 			std::vector<Detection> lane_detections, drivable_detections, deteccoes_obstaculos;
// 			for (const auto &det : res)
// 			{
// 				if (det.class_id == 0 && det.conf > 0.5f)
// 					drivable_detections.push_back(det);
// 				if (det.class_id == 1 && det.conf > 0.5f)
// 					lane_detections.push_back(det);
// 			}

// 			cv::Mat overlay, lane_vis, drivable_vis;
// 			float pid_angle = 0.0f;
// 			cv::Mat roi_mask = jetracer::vision::gerar_trapezio_dinamico_from_detections(cv::Size(320, 320), lane_detections);

// 			if (!lane_detections.empty())
// 			{
// 				cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 				cv::cuda::GpuMat gpu_lane_mask;
// 				gpu_lane_mask.upload(lane_mask);
// 				cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
// 				cv::Mat cleaned_lane_mask;
// 				gpu_cleaned_lane.download(cleaned_lane_mask);
// 				cv::Mat lower_lane = cleaned_lane_mask(cv::Range(160, 320), cv::Range::all());
// 				lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
// 				cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);
// 				cv::cvtColor(lower_lane, lane_vis, cv::COLOR_GRAY2BGR);
// 				std::tie(pid_angle, overlay) = jetracer::pid::PIDexecute(lower_lane, 0);
// 				int rounded_angle = static_cast<int>(std::round(pid_angle));
// 				std::cout << "[DEBUG MAIN]] Sending steering angle: " << rounded_angle << std::endl;

// 				jetracer.smooth_steering(rounded_angle, 10);
// 				// jetracer.set_steering(rounded_angle);
// 			}
// 			else
// 			{
// 				lane_vis = cv::Mat::zeros(160, 320, CV_8UC3);
// 				overlay = resized.clone();
// 			}

// 			if (!drivable_detections.empty())
// 			{
// 				cv::Mat drivable_mask = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections)[0];
// 				cv::Mat lower_drivable = drivable_mask(cv::Range(160, 320), cv::Range::all());
// 				lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
// 				cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);
// 				cv::cvtColor(lower_drivable, drivable_vis, cv::COLOR_GRAY2BGR);

// 				cv::Mat roi_mask_lower = roi_mask(cv::Range(160, 320), cv::Range::all()).clone();
// 				cv::Mat drivable_roi;
// 				cv::bitwise_and(lower_drivable, roi_mask_lower, drivable_roi);

// 				int total_roi_pixels = cv::countNonZero(roi_mask_lower);
// 				int white_pixels = cv::countNonZero(drivable_roi);
// 				float black_ratio = 1.0f - static_cast<float>(white_pixels) / total_roi_pixels;

// 				obstrucao_detectada = (black_ratio > 0.3f);

// 				for (const auto &det : res)
// 				{
// 					if (det.class_id != 0 && det.class_id != 1 && det.conf > 0.4f)
// 					{
// 						int cx = static_cast<int>((det.bbox[0] + det.bbox[2]) / 2.0f * 320);
// 						int cy = static_cast<int>((det.bbox[1] + det.bbox[3]) / 2.0f * 320);
// 						if (cy >= 160 && cy < 320 && drivable_mask.at<float>(cy, cx) > 0.5f)
// 						{
// 							std::cout << "[ALERTA] Objeto '" << labels_map[det.class_id] << "' sobre area drivable!" << std::endl;
// 							modo_emergencia = true;
// 							deteccoes_obstaculos.push_back(det);
// 						}
// 					}
// 				}
// 			}
// 			else
// 			{
// 				drivable_vis = cv::Mat::zeros(160, 320, CV_8UC3);
// 			}

// 			float velocidade_dinamica = calcular_velocidade_dinamica(static_cast<int>(pid_angle));
// 			float current_speed = (modo_emergencia || obstrucao_detectada) ? -5 : velocidade_dinamica;

// 			if (current_speed != last_speed)
// 			{
// 				jetracer.set_speed(current_speed, static_cast<int>(pid_angle));
// 				last_speed = current_speed;
// 			}

// 			for (const auto &det : deteccoes_obstaculos)
// 			{
// 				int x1 = static_cast<int>(det.bbox[0] * 320);
// 				int y1 = static_cast<int>(det.bbox[1] * 320);
// 				int x2 = static_cast<int>(det.bbox[2] * 320);
// 				int y2 = static_cast<int>(det.bbox[3] * 320);
// 				cv::rectangle(overlay, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 0, 255), 2);
// 				cv::putText(overlay, labels_map[det.class_id], cv::Point(x1, y1 - 5),
// 							cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
// 			}

// 			cv::resize(overlay, overlay, cv::Size(320, 160));
// 			cv::resize(lane_vis, lane_vis, cv::Size(320, 160));
// 			cv::resize(drivable_vis, drivable_vis, cv::Size(320, 160));

// 			cv::Mat top_row;
// 			cv::hconcat(std::vector<cv::Mat>{overlay, lane_vis, drivable_vis}, top_row);

// 			// cv::imshow("Debug Stream", top_row);
// 			// cv::waitKey(1);

// 			// Exibir na janela do stream
// 			writer.write(top_row);

// 			auto t_end = std::chrono::high_resolution_clock::now();
// 			float fps = 1000.0f / std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
// 			std::cout << "[INFO] FPS: " << fps << std::endl;

// 			frame_id++;
// 			if (cv::waitKey(1) == 27)
// 				break;
// 		}

// 		jetracer.stop();
// 		cap.release();
// 		writer.release();
// 		cv::destroyAllWindows();
// 		cudaStreamDestroy(stream);
// 		CUDA_CHECK(cudaFree(device_buffers[0]));
// 		CUDA_CHECK(cudaFree(device_buffers[1]));
// 		CUDA_CHECK(cudaFree(device_buffers[2]));
// 		CUDA_CHECK(cudaFree(decode_ptr_device));
// 		delete[] decode_ptr_host;
// 		delete[] output_buffer_host;
// 		delete[] output_seg_buffer_host;
// 		delete context;
// 		delete engine;
// 		delete runtime;
// 		cuda_preprocess_destroy();

// 		std::cout << "[INFO] Finalizado com sucesso." << std::endl;
// 		return 0;
// 	}
// 	catch (const std::exception &e)
// 	{
// 		std::cerr << "[ERROR] " << e.what() << std::endl;
// 		if (jetracer_ptr)
// 			jetracer_ptr->stop();
// 		return 1;
// 	}
// }









// #include "cuda_utils.h"
// #include "model.h"
// #include "config.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "logging.h"
// #include "utils.h"
// #include "jetracer/pid_controller.hpp"
// #include "jetracer/jetracer.hpp"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include "jetracer/gpu_mask.hpp"
// #include <opencv2/opencv.hpp>
// #include <opencv2/cudaimgproc.hpp>
// #include <opencv2/cudawarping.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <filesystem>
// #include <csignal>
// #include <iostream>
// #include <vector>
// #include <chrono>
// #include <cmath>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// jetracer::control::JetRacer *jetracer_ptr = nullptr;

// void signal_handler(int)
// {
// 	std::cout << "\n[!] Ctrl+C detected. Stopping the JetRacer..." << std::endl;
// 	if (jetracer_ptr)
// 		jetracer_ptr->stop();
// 	std::_Exit(0);
// }

// int main()
// {
// 	std::cout << "=== YOLOv8 Segmentation + PID + Stream ===" << std::endl;

// 	fs::create_directories("outputs/lanes/");
// 	fs::create_directories("outputs/drivable/");
// 	fs::create_directories("outputs/roi_debug/");

// 	try
// 	{
// 		jetracer::control::JetRacer jetracer(0x40, 0x60);
// 		jetracer_ptr = &jetracer;
// 		signal(SIGINT, signal_handler);
// 		jetracer.start();

// 		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
// 		std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
// 		std::string cuda_post_process = "c";
// 		cudaSetDevice(kGpuId);

// 		IRuntime *runtime = nullptr;
// 		ICudaEngine *engine = nullptr;
// 		IExecutionContext *context = nullptr;
// 		deserialize_engine(engine_name, &runtime, &engine, &context);

// 		cudaStream_t stream;
// 		CUDA_CHECK(cudaStreamCreate(&stream));
// 		cuda_preprocess_init(kMaxInputImageSize);

// 		float *device_buffers[3], *output_buffer_host = nullptr, *output_seg_buffer_host = nullptr;
// 		float *decode_ptr_host = nullptr, *decode_ptr_device = nullptr;

// 		std::unordered_map<int, std::string> labels_map;
// 		read_labels(labels_filename, labels_map);
// 		assert(kNumClass == labels_map.size());

// 		prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
// 				   &output_buffer_host, &output_seg_buffer_host,
// 				   &decode_ptr_host, &decode_ptr_device, cuda_post_process);

// 		std::string pipeline =
// 			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
// 			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
// 		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
// 		if (!cap.isOpened())
// 		{
// 			std::cerr << "[ERROR] Failed to open camera." << std::endl;
// 			return 1;
// 		}

// 		cv::VideoWriter writer(
// 			"appsrc ! videoconvert ! x264enc tune=zerolatency bitrate=500 speed-preset=superfast ! "
// 			"rtph264pay ! udpsink host=100.124.102.80 port=5000 sync=false",
// 			cv::CAP_GSTREAMER, 0, 30, cv::Size(960, 160), true);
// 		if (!writer.isOpened())
// 		{
// 			std::cerr << "[ERROR] Failed to open GStreamer VideoWriter (UDP)." << std::endl;
// 			return 1;
// 		}

// 		cv::Mat frame;
// 		cv::cuda::GpuMat gpu_frame, gpu_resized;
// 		int frame_id = 0;
// 		bool obstrucao_detectada = false;
// 		static int last_speed = -999;

// 		while (true)
// 		{
// 			auto t_start = std::chrono::high_resolution_clock::now();

// 			cap >> frame;
// 			if (frame.empty()) break;

// 			gpu_frame.upload(frame);
// 			cv::cuda::resize(gpu_frame, gpu_resized, cv::Size(320, 320));
// 			cv::Mat resized;
// 			gpu_resized.download(resized);
// 			std::vector<cv::Mat> img_batch = {resized};
// 			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

// 			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
// 				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

// 			std::vector<std::vector<Detection>> res_batch;
// 			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
// 			auto &res = res_batch[0];

// 			std::vector<Detection> lane_detections, drivable_detections;
// 			for (const auto &det : res)
// 			{
// 				if (det.class_id == 0 && det.conf > 0.5f)
// 					drivable_detections.push_back(det);
// 				if (det.class_id == 1 && det.conf > 0.5f)
// 					lane_detections.push_back(det);
// 			}

// 			cv::Mat overlay, lane_vis, drivable_vis;
// 			float pid_angle = 0.0f;
// 			cv::Mat roi_mask = jetracer::vision::gerar_trapezio_dinamico_from_detections(cv::Size(320, 320), lane_detections);

// 			if (!lane_detections.empty())
// 			{
// 				cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 				cv::cuda::GpuMat gpu_lane_mask;
// 				gpu_lane_mask.upload(lane_mask);
// 				cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
// 				cv::Mat cleaned_lane_mask;
// 				gpu_cleaned_lane.download(cleaned_lane_mask);
// 				cv::Mat lower_lane = cleaned_lane_mask(cv::Range(160, 320), cv::Range::all());
// 				lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
// 				cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);
// 				cv::cvtColor(lower_lane, lane_vis, cv::COLOR_GRAY2BGR);
// 				std::tie(pid_angle, overlay) = jetracer::pid::PIDexecute(lower_lane, 0);
// 				int rounded_angle = static_cast<int>(std::round(pid_angle));
// 				jetracer.smooth_steering(rounded_angle, 7);
// 			}
// 			else
// 			{
// 				lane_vis = cv::Mat::zeros(160, 320, CV_8UC3);
// 				overlay = resized.clone();
// 			}

// 			if (!drivable_detections.empty())
// 			{
// 				cv::Mat drivable_mask = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections)[0];
// 				cv::Mat lower_drivable = drivable_mask(cv::Range(160, 320), cv::Range::all());
// 				lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
// 				cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);
// 				cv::cvtColor(lower_drivable, drivable_vis, cv::COLOR_GRAY2BGR);

// 				cv::Mat roi_mask_lower = roi_mask(cv::Range(160, 320), cv::Range::all()).clone();
// 				cv::Mat drivable_roi;
// 				cv::bitwise_and(lower_drivable, roi_mask_lower, drivable_roi);

// 				int total_roi_pixels = cv::countNonZero(roi_mask_lower);
// 				int white_pixels = cv::countNonZero(drivable_roi);
// 				float black_ratio = 1.0f - static_cast<float>(white_pixels) / total_roi_pixels;

// 				if (black_ratio > 0.3f)
// 				{
// 					std::cout << "[WARNING] Obstrução detectada na ROI! Porcentagem preta: " << (black_ratio * 100.0f) << "%" << std::endl;
// 					obstrucao_detectada = true;
// 				}
// 				else
// 				{
// 					obstrucao_detectada = false;
// 				}
// 			}
// 			else
// 			{
// 				drivable_vis = cv::Mat::zeros(160, 320, CV_8UC3);
// 			}

// 			int current_speed = obstrucao_detectada ? -5 : 42;
// 			if (current_speed != last_speed)
// 			{
// 				jetracer.set_speed(current_speed, static_cast<int>(pid_angle));
// 				last_speed = current_speed;
// 			}

// 			cv::resize(overlay, overlay, cv::Size(320, 160));
// 			cv::resize(lane_vis, lane_vis, cv::Size(320, 160));
// 			cv::resize(drivable_vis, drivable_vis, cv::Size(320, 160));

// 			cv::Mat combined;
// 			cv::hconcat(std::vector<cv::Mat>{overlay, lane_vis, drivable_vis}, combined);
// 			writer.write(combined);

// 			auto t_end = std::chrono::high_resolution_clock::now();
// 			float fps = 1000.0f / std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
// 			std::cout << "[INFO] FPS: " << fps << std::endl;

// 			frame_id++;
// 			if (cv::waitKey(1) == 27) break;
// 		}

// 		jetracer.stop();
// 		cap.release();
// 		writer.release();
// 		cv::destroyAllWindows();
// 		cudaStreamDestroy(stream);
// 		CUDA_CHECK(cudaFree(device_buffers[0]));
// 		CUDA_CHECK(cudaFree(device_buffers[1]));
// 		CUDA_CHECK(cudaFree(device_buffers[2]));
// 		CUDA_CHECK(cudaFree(decode_ptr_device));
// 		delete[] decode_ptr_host;
// 		delete[] output_buffer_host;
// 		delete[] output_seg_buffer_host;
// 		delete context;
// 		delete engine;
// 		delete runtime;
// 		cuda_preprocess_destroy();

// 		std::cout << "[INFO] Finalizado com sucesso." << std::endl;
// 		return 0;
// 	}
// 	catch (const std::exception &e)
// 	{
// 		std::cerr << "[ERROR] " << e.what() << std::endl;
// 		if (jetracer_ptr) jetracer_ptr->stop();
// 		return 1;
// 	}
// }




// #include "cuda_utils.h"
// #include "model.h"
// #include "config.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "logging.h"
// #include "utils.h"
// #include "jetracer/pid_controller.hpp"
// #include "jetracer/jetracer.hpp"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include "jetracer/gpu_mask.hpp"
// #include <opencv2/opencv.hpp>
// #include <opencv2/cudaimgproc.hpp>
// #include <opencv2/cudawarping.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <filesystem>
// #include <csignal>
// #include <iostream>
// #include <vector>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// jetracer::control::JetRacer *jetracer_ptr = nullptr;

// void signal_handler(int)
// {
// 	std::cout << "\n[!] Ctrl+C detected. Stopping the JetRacer..." << std::endl;
// 	if (jetracer_ptr)
// 		jetracer_ptr->stop();
// 	std::_Exit(0);
// }

// int main()
// {
// 	std::cout << "=== YOLOv8 Segmentation + Streaming + JetRacer Integration ===" << std::endl;

// 	fs::create_directories("outputs/lanes/");
// 	fs::create_directories("outputs/drivable/");
// 	fs::create_directories("outputs/roi_debug/");

// 	float last_speed = 0.0f;

// 	try
// 	{
// 		// === Init JetRacer ===
// 		jetracer::control::JetRacer jetracer(0x40, 0x60);
// 		jetracer_ptr = &jetracer;
// 		signal(SIGINT, signal_handler);
// 		jetracer.start();

// 		// === Init Inference ===
// 		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
// 		std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
// 		std::string cuda_post_process = "c";
// 		cudaSetDevice(kGpuId);

// 		IRuntime *runtime = nullptr;
// 		ICudaEngine *engine = nullptr;
// 		IExecutionContext *context = nullptr;
// 		deserialize_engine(engine_name, &runtime, &engine, &context);

// 		cudaStream_t stream;
// 		CUDA_CHECK(cudaStreamCreate(&stream));
// 		cuda_preprocess_init(kMaxInputImageSize);

// 		float *device_buffers[3], *output_buffer_host = nullptr, *output_seg_buffer_host = nullptr;
// 		float *decode_ptr_host = nullptr, *decode_ptr_device = nullptr;

// 		std::unordered_map<int, std::string> labels_map;
// 		read_labels(labels_filename, labels_map);
// 		assert(kNumClass == labels_map.size());

// 		prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
// 					   &output_buffer_host, &output_seg_buffer_host,
// 					   &decode_ptr_host, &decode_ptr_device, cuda_post_process);

// 		// === Init Camera ===
// 		std::string pipeline =
// 			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
// 			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
// 		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
// 		if (!cap.isOpened())
// 		{
// 			std::cerr << "[ERROR] Failed to open camera." << std::endl;
// 			return 1;
// 		}

// 		// === Init UDP Stream ===
// 		std::string remote_ip = "100.124.102.80";
// 		int port = 5000;
// 		cv::VideoWriter writer(
// 			"appsrc ! videoconvert ! x264enc tune=zerolatency bitrate=500 speed-preset=superfast ! "
// 			"rtph264pay ! udpsink host=" +
// 				remote_ip + " port=" + std::to_string(port) + " sync=false",
// 			cv::CAP_GSTREAMER, 0, 30, cv::Size(320, 320), true);
// 		if (!writer.isOpened())
// 		{
// 			std::cerr << "[ERROR] Failed to open GStreamer VideoWriter (UDP)." << std::endl;
// 			return 1;
// 		}

// 		// === ROI Mask ===
// 		cv::Mat roi_mask = cv::Mat::zeros(320, 320, CV_8UC1);
// 		std::vector<cv::Point> trapezoid = {
// 			cv::Point(80, 160), cv::Point(240, 160),
// 			cv::Point(320, 320), cv::Point(0, 320)};
// 		cv::fillConvexPoly(roi_mask, trapezoid, cv::Scalar(255));

// 		cv::Mat frame;
// 		cv::cuda::GpuMat gpu_frame, gpu_resized;
// 		int frame_id = 0;
// 		cv::Mat drivable_roi;

// 		while (true)
// 		{
// 			cap >> frame;
// 			if (frame.empty())
// 				break;

// 			gpu_frame.upload(frame);
// 			cv::cuda::resize(gpu_frame, gpu_resized, cv::Size(320, 320));
// 			cv::Mat resized;
// 			gpu_resized.download(resized);
// 			std::vector<cv::Mat> img_batch = {resized};
// 			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

// 			// Inference
// 			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
// 				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

// 			std::vector<std::vector<Detection>> res_batch;
// 			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
// 			auto &res = res_batch[0];

// 			// === Separar Detecções ===
// 			std::vector<Detection> lane_detections, drivable_detections;
// 			for (const auto &det : res)
// 			{
// 				if (det.class_id == 0 && det.conf > 0.5f)
// 					drivable_detections.push_back(det);
// 				if (det.class_id == 1 && det.conf > 0.5f)
// 					lane_detections.push_back(det);
// 			}

// 			// === Máscara de Faixa ===
// 			cv::Mat overlay = resized.clone();
// 			if (!lane_detections.empty())
// 			{
// 				cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 				cv::cuda::GpuMat gpu_lane_mask;
// 				gpu_lane_mask.upload(lane_mask);
// 				cv::cuda::GpuMat gpu_cleaned = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
// 				cv::Mat cleaned_lane_mask;
// 				gpu_cleaned.download(cleaned_lane_mask);

// 				cv::Mat lower_lane = cleaned_lane_mask(cv::Range(160, 320), cv::Range::all());
// 				lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
// 				cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);
// 				cv::imwrite("outputs/lanes/lane_mask_" + std::to_string(frame_id) + ".png", lower_lane);
// 			}

// 			// === Máscara Drivable + Obstrução ===
// 			if (!drivable_detections.empty())
// 			{
// 				cv::Mat drivable_mask = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections)[0];
// 				cv::Mat lower_drivable = drivable_mask(cv::Range(160, 320), cv::Range::all());
// 				lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
// 				cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);

// 				cv::Mat roi_mask_lower = roi_mask(cv::Range(160, 320), cv::Range::all());
// 				cv::Mat drivable_roi;
// 				cv::bitwise_and(lower_drivable, roi_mask_lower, drivable_roi);
// 				cv::imwrite("outputs/drivable/drivable_roi_" + std::to_string(frame_id) + ".png", drivable_roi);

// 				int total_roi_pixels = cv::countNonZero(roi_mask_lower);
// 				int white_pixels = cv::countNonZero(drivable_roi);
// 				int black_pixels = total_roi_pixels - white_pixels;
// 				float black_ratio = static_cast<float>(black_pixels) / total_roi_pixels;

// 				if (black_ratio > 0.3f)
// 				{
// 					std::cout << "[WARNING] Obstruction on ROI! "
// 							  << "Porcentagem preta: " << (black_ratio * 100.0f) << "%" << std::endl;
// 					float desired_speed = -5.0f;
// 					if (std::abs(desired_speed - last_speed) > 0.5f)
// 					{x\
// 						jetracer.set_speed(desired_speed, 0);
// 						last_speed = desired_speed;
// 					}
// 				}
// 				else
// 				{
// 					std::cout << "[INFO] Pista livre! Acelerando..." << std::endl;
// 					float desired_speed = 37.0f;
// 					if (std::abs(desired_speed - last_speed) > 0.5f)
// 					{
// 						jetracer.set_speed(desired_speed, 0);
// 						last_speed = desired_speed;
// 					}
// 				}
// 			}

// 			// === STREAMING OVERLAY ===
// 			// std::vector<cv::Mat> lane_masks = process_mask(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 			// draw_mask_bbox(overlay, lane_detections, lane_masks, labels_map);

// 			for (const auto &det : res)
// 			{
// 				if (det.class_id == 0) // Ignora drivable
// 					continue;

// 				int x = static_cast<int>(det.bbox[0]);
// 				int y = static_cast<int>(det.bbox[1]);
// 				int w = static_cast<int>(det.bbox[2]);
// 				int h = static_cast<int>(det.bbox[3]);

// 				cv::Rect rect(x, y, w, h);
// 				cv::Scalar color(0, 255, 0); // verde
// 				cv::rectangle(overlay, rect, color, 2);

// 				std::string label = labels_map[det.class_id] + " " + std::to_string(int(det.conf * 100)) + "%";
// 				int baseline = 0;
// 				cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
// 				cv::rectangle(overlay, cv::Point(x, y - label_size.height - 4),
// 							  cv::Point(x + label_size.width, y), color, cv::FILLED);
// 				cv::putText(overlay, label, cv::Point(x, y - 2), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
// 			}

// 			// cv::circle(overlay, cv::Point(160, 160), 4, cv::Scalar(0, 255, 255), -1);
// 			cv::Mat drivable_roi_color;
// 			cv::cvtColor(drivable_roi, drivable_roi_color, cv::COLOR_GRAY2BGR);
// 			cv::resize(drivable_roi_color, drivable_roi_color, overlay.size());

// 			// Concatenar lado a lado
// 			cv::Mat stream_view;
// 			cv::hconcat(overlay, drivable_roi_color, stream_view);

// 			// Escrever no stream
// 			writer.write(stream_view);

// 			frame_id++;
// 			if (cv::waitKey(1) == 27)
// 				break;
// 		}

// 		// Cleanup
// 		jetracer.stop();
// 		cap.release();
// 		writer.release();
// 		cv::destroyAllWindows();
// 		cudaStreamDestroy(stream);
// 		CUDA_CHECK(cudaFree(device_buffers[0]));
// 		CUDA_CHECK(cudaFree(device_buffers[1]));
// 		CUDA_CHECK(cudaFree(device_buffers[2]));
// 		CUDA_CHECK(cudaFree(decode_ptr_device));
// 		delete[] decode_ptr_host;
// 		delete[] output_buffer_host;
// 		delete[] output_seg_buffer_host;
// 		delete context;
// 		delete engine;
// 		delete runtime;
// 		cuda_preprocess_destroy();

// 		std::cout << "[INFO] Finalizado com sucesso." << std::endl;
// 		return 0;
// 	}
// 	catch (const std::exception &e)
// 	{
// 		std::cerr << "[ERROR] " << e.what() << std::endl;
// 		if (jetracer_ptr)
// 			jetracer_ptr->stop();
// 		return 1;
// 	}
// }



// /*
// Atualmente verifica, corretamente, se ha obstruções na área dirigível (DENTRO DO TRAPEZIO).
// */
#include "cuda_utils.h"
#include "model.h"
#include "config.h"
#include "postprocess.h"
#include "preprocess.h"
#include "logging.h"
#include "utils.h"
#include "jetracer/computer_vision.hpp"
#include "jetracer/yolo_infer.hpp"
#include "jetracer/gpu_mask.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;
using namespace nvinfer1;
Logger gLogger;

const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

int main()
{
	std::cout << "=== YOLOv8 Segmentation for Lane and Drivable Area Masks ===" << std::endl;

	// Create output directories
	fs::create_directories("outputs/lanes/");
	fs::create_directories("outputs/drivable/");
	fs::create_directories("outputs/roi_debug/");

	try
	{
		// Initialize CUDA and TensorRT
		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
		std::string cuda_post_process = "c";
		std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
		cudaSetDevice(kGpuId);

		IRuntime *runtime = nullptr;
		ICudaEngine *engine = nullptr;
		IExecutionContext *context = nullptr;
		deserialize_engine(engine_name, &runtime, &engine, &context);

		cudaStream_t stream;
		CUDA_CHECK(cudaStreamCreate(&stream));
		cuda_preprocess_init(kMaxInputImageSize);

		float *device_buffers[3];
		float *output_buffer_host = nullptr;
		float *output_seg_buffer_host = nullptr;
		float *decode_ptr_host = nullptr;
		float *decode_ptr_device = nullptr;

		std::unordered_map<int, std::string> labels_map;
		read_labels(labels_filename, labels_map);
		assert(kNumClass == labels_map.size());

		prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
					   &output_buffer_host, &output_seg_buffer_host,
					   &decode_ptr_host, &decode_ptr_device, cuda_post_process);

		// Initialize camera
		std::string pipeline =
			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
		if (!cap.isOpened())
		{
			std::cerr << "[ERROR] Failed to open camera." << std::endl;
			return 1;
		}

		// Create trapezoidal ROI mask (320x320)
		cv::Mat roi_mask = cv::Mat::zeros(320, 320, CV_8UC1);
		std::vector<cv::Point> trapezoid = {
			cv::Point(80, 160),	 // top-left 80, 160 | 100 160 |
			cv::Point(240, 160), // top-right 240, 160 | 220 160 |
			cv::Point(320, 320), // bottom-right 320, 320 | 320 320 |
			cv::Point(0, 320)	 // bottom-left 0, 320 | 0 320 |
		};
		cv::fillConvexPoly(roi_mask, trapezoid, cv::Scalar(255));

		cv::Mat frame;
		cv::cuda::GpuMat gpu_frame, gpu_resized;
		int frame_id = 0;
		int lane_count = 0;
		int drivable_count = 0;
		const int max_images = 5;

		while (true)
		{
			cap >> frame;
			if (frame.empty())
				break;

			gpu_frame.upload(frame);
			cv::cuda::resize(gpu_frame, gpu_resized, cv::Size(320, 320));
			cv::Mat resized;
			gpu_resized.download(resized);
			std::vector<cv::Mat> img_batch = {resized};
			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

			// --- ROI Debug Visualização ---
			cv::Mat debug_frame = resized.clone();
			cv::polylines(debug_frame, trapezoid, true, cv::Scalar(0, 0, 255), 2);

			cv::Mat mask_color = cv::Mat::zeros(resized.size(), CV_8UC3);
			std::vector<std::vector<cv::Point>> poly = {trapezoid};
			cv::fillPoly(mask_color, poly, cv::Scalar(0, 0, 255));
			cv::Mat overlay;
			cv::addWeighted(resized, 0.7, mask_color, 0.3, 0.0, overlay);

			// Salvar SEMPRE
			cv::imwrite("outputs/roi_debug/frame_with_roi_" + std::to_string(frame_id) + ".png", debug_frame);
			cv::imwrite("outputs/roi_debug/frame_with_roi_overlay_" + std::to_string(frame_id) + ".png", overlay);

			// Exibir
			cv::imshow("Frame with ROI", debug_frame);
			cv::imshow("ROI Overlay", overlay);

			// --- Inferência + Pós-processamento ---
			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

			std::vector<std::vector<Detection>> res_batch;
			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
			auto &res = res_batch[0];

			std::vector<Detection> lane_detections, drivable_detections;
			for (const auto &det : res)
			{
				if (det.class_id == 0 && det.conf > 0.5f)
					drivable_detections.push_back(det);
				if (det.class_id == 1 && det.conf > 0.5f)
					lane_detections.push_back(det);
			}

			if (!lane_detections.empty())
			{
				cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
				cv::cuda::GpuMat gpu_lane_mask;
				gpu_lane_mask.upload(lane_mask);
				cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
				cv::Mat cleaned_lane_mask;
				gpu_cleaned_lane.download(cleaned_lane_mask);

				cv::Mat lower_lane = cleaned_lane_mask(cv::Range(160, 320), cv::Range::all());
				lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
				cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);

				cv::imwrite("outputs/lanes/lane_mask_" + std::to_string(frame_id) + ".png", lower_lane);
				std::cout << "[INFO] Saved lane mask: " << frame_id << std::endl;
			}

			if (!drivable_detections.empty())
			{
				auto drivable = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);
				cv::Mat drivable_mask = drivable[0];

				cv::Mat lower_drivable = drivable_mask(cv::Range(160, 320), cv::Range::all());
				lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
				cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);

				cv::Mat roi_mask_lower = roi_mask(cv::Range(160, 320), cv::Range::all());
				cv::Mat drivable_roi;
				cv::bitwise_and(lower_drivable, roi_mask_lower, drivable_roi);

				cv::imwrite("outputs/drivable/drivable_roi_" + std::to_string(frame_id) + ".png", drivable_roi);
				std::cout << "[INFO] Saved drivable ROI mask: " << frame_id << std::endl;

				cv::imwrite("outputs/drivable/drivable_roi_" + std::to_string(frame_id) + ".png", drivable_roi);
				std::cout << "[INFO] Saved drivable ROI mask: " << frame_id << std::endl;

				// --- Análise de falhas / objetos na área dirigível ---
				// Garante que a máscara do trapézio é binária
				roi_mask_lower = roi_mask(cv::Range(160, 320), cv::Range::all());
				cv::threshold(roi_mask_lower, roi_mask_lower, 127, 255, cv::THRESH_BINARY);

				// Isola a parte da drivable dentro do trapézio
				cv::Mat drivable_inside_roi;
				cv::bitwise_and(lower_drivable, roi_mask_lower, drivable_inside_roi);

				// Conta os pixels na ROI (área branca do trapézio)
				int total_roi_pixels = cv::countNonZero(roi_mask_lower);

				// Conta os brancos da drivable dentro da ROI
				int white_pixels = cv::countNonZero(drivable_inside_roi);

				// Obstrução = parte da ROI onde não há drivable
				int black_pixels = total_roi_pixels - white_pixels;
				float black_ratio = static_cast<float>(black_pixels) / total_roi_pixels;

				if (black_ratio > 0.3f) // Ajuste esse limiar conforme necessário
				{
					std::cout << "[WARNING] Obstrução detectada na ROI! "
							  << "Porcentagem preta: " << (black_ratio * 100.0f) << "%" << std::endl;
				}
			}

			frame_id++;

			int key = cv::waitKey(1);
			if (key == 27)
				break;
			else if (key == 32)
				cv::waitKey(0); // Espaço pausa
		}

		// Cleanup
		cap.release();
		cudaStreamDestroy(stream);
		CUDA_CHECK(cudaFree(device_buffers[0]));
		CUDA_CHECK(cudaFree(device_buffers[1]));
		CUDA_CHECK(cudaFree(device_buffers[2]));
		CUDA_CHECK(cudaFree(decode_ptr_device));
		delete[] decode_ptr_host;
		delete[] output_buffer_host;
		delete[] output_seg_buffer_host;
		delete context;
		delete engine;
		delete runtime;
		cuda_preprocess_destroy();

		std::cout << "Finished saving " << lane_count << " lane masks and " << drivable_count << " drivable masks" << std::endl;
		return 0;
	}
	catch (const std::exception &e)
	{
		std::cerr << "[ERROR] " << e.what() << std::endl;
		return 1;
	}
}
