// // Path: yolov8/main.cpp Using image files
// #include "jetracer/pid_controller.hpp"
// #include "jetracer/jetracer.hpp"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include <opencv2/opencv.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <chrono>
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
// #include "cuda_utils.h"
// #include "logging.h"
// #include "model.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "utils.h"
// #include <filesystem>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// int main()
// {
// 	// Parâmetros
// 	std::string engine_name = "/home/jetson/models_/20250625_best_15class.engine";
// 	std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
// 	std::string image_dir = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/imgs/train/";
// 	std::string output_dir = "outputs/";
// 	int class_id_lane = 3;

// 	// Inicializa
// 	cudaSetDevice(kGpuId);
// 	IRuntime *runtime = nullptr;
// 	ICudaEngine *engine = nullptr;
// 	IExecutionContext *context = nullptr;
// 	deserialize_engine(engine_name, &runtime, &engine, &context);

// 	cudaStream_t stream;
// 	CUDA_CHECK(cudaStreamCreate(&stream));
// 	cuda_preprocess_init(kMaxInputImageSize);

// 	float *device_buffers[3];
// 	float *output_buffer_host = nullptr;
// 	float *output_seg_buffer_host = nullptr;
// 	float *decode_ptr_host = nullptr;
// 	float *decode_ptr_device = nullptr;

// 	std::unordered_map<int, std::string> labels_map;
// 	read_labels(labels_filename, labels_map);

// 	prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
// 				   &output_buffer_host, &output_seg_buffer_host,
// 				   &decode_ptr_host, &decode_ptr_device, "c");

// 	fs::create_directories(output_dir);
// 	std::vector<fs::path> image_paths;

// 	for (const auto &entry : fs::directory_iterator(image_dir))
// 	{
// 		std::string ext = entry.path().extension().string();
// 		std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
// 		if (ext == ".jpg" || ext == ".png")
// 			image_paths.push_back(entry.path());
// 	}

// 	std::sort(image_paths.begin(), image_paths.end());

// 	for (const auto &path : image_paths)
// 	{
// 		cv::Mat frame = cv::imread(path.string());
// 		if (frame.empty())
// 		{
// 			std::cerr << "Failed to read " << path << std::endl;
// 			continue;
// 		}

// 		cv::resize(frame, frame, cv::Size(320, 320));

// 		std::cout << "Processing: " << path.filename() << std::endl;

// 		std::vector<cv::Mat> img_batch = {frame};
// 		cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);
// 		infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host,
// 			  1, decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], "c");

// 		std::vector<std::vector<Detection>> res_batch;
// 		batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
// 		auto &res = res_batch[0];

// 		std::vector<Detection> lane_detections;
// 		for (const auto &det : res)
// 		{
// 			if (det.class_id == class_id_lane)
// 				lane_detections.push_back(det);
// 		}

// 		auto masks = process_mask(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 		cv::Mat display = frame.clone();
// 		cv::Mat merged_mask = cv::Mat::zeros(kInputH, kInputW, CV_8UC1);

// 		for (size_t i = 0; i < masks.size(); ++i)
// 		{
// 			cv::Mat mask_bin;
// 			cv::threshold(masks[i], mask_bin, 0.5, 255, cv::THRESH_BINARY);
// 			mask_bin.convertTo(mask_bin, CV_8UC1);
// 			cv::resize(mask_bin, mask_bin, merged_mask.size());
// 			cv::bitwise_or(merged_mask, mask_bin, merged_mask); // soma tudo
// 		}

// 		// Overlay da máscara final
// 		cv::Mat color_mask;
// 		cv::applyColorMap(merged_mask, color_mask, cv::COLORMAP_JET);
// 		cv::resize(color_mask, color_mask, display.size());
// 		cv::addWeighted(display, 1.0, color_mask, 0.5, 0.0, display);

// 		// Salvar apenas a máscara unificada e imagem com overlay
// 		std::string merged_mask_name = output_dir + "mask_" + path.filename().string();
// 		cv::imwrite(merged_mask_name, merged_mask);

// 		std::string out_name = output_dir + path.filename().string();
// 		cv::imwrite(out_name, display);
// 		cv::imshow("Detections", display);
// 		cv::waitKey(500);
// 	}

// 	cudaStreamDestroy(stream);
// 	CUDA_CHECK(cudaFree(device_buffers[0]));
// 	CUDA_CHECK(cudaFree(device_buffers[1]));
// 	CUDA_CHECK(cudaFree(device_buffers[2]));
// 	CUDA_CHECK(cudaFree(decode_ptr_device));
// 	delete[] decode_ptr_host;
// 	delete[] output_buffer_host;
// 	delete[] output_seg_buffer_host;
// 	delete context;
// 	delete engine;
// 	delete runtime;
// 	cuda_preprocess_destroy();

// 	return 0;
// }

// Arquivo: main_gpu_optimized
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
// #include <opencv2/imgproc.hpp>
// #include <opencv2/opencv.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <chrono>
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
// #include <filesystem>
// #include "logging.h"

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
// 	std::cout << "=== PID + YOLOv8 segmentation (GPU Optimized) ===" << std::endl;
// 	fs::create_directories("outputs/overlay/");
// 	fs::create_directories("outputs/mask/");

// 	try {
// 		cv::Mat cameraMatrix, distCoeffs;
// 		cv::FileStorage fs("/home/jetson/calibration_camera/calibration.yml", cv::FileStorage::READ);
// 		if (!fs.isOpened()) {
// 			std::cerr << "[ERROR] Not able to open calibration file." << std::endl;
// 			return -1;
// 		}
// 		fs["CameraMatrix"] >> cameraMatrix;
// 		fs["DistCoeffs"] >> distCoeffs;
// 		fs.release();

// 		cv::Mat map1, map2;
// 		cv::initUndistortRectifyMap(cameraMatrix, distCoeffs, cv::Mat(), cameraMatrix, cv::Size(320, 320), CV_32FC1, map1, map2);
// 		cv::cuda::GpuMat gpu_map1(map1), gpu_map2(map2);

// 		jetracer::control::JetRacer jetracer(0x40, 0x60);
// 		jetracer_ptr = &jetracer;
// 		signal(SIGINT, signal_handler);
// 		jetracer.start();

// 		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
// 		std::string cuda_post_process = "c";
// 		std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
// 		cudaSetDevice(kGpuId);

// 		IRuntime *runtime = nullptr;
// 		ICudaEngine *engine = nullptr;
// 		IExecutionContext *context = nullptr;
// 		deserialize_engine(engine_name, &runtime, &engine, &context);

// 		cudaStream_t stream;
// 		CUDA_CHECK(cudaStreamCreate(&stream));
// 		cuda_preprocess_init(kMaxInputImageSize);

// 		float *device_buffers[3];
// 		float *output_buffer_host = nullptr;
// 		float *output_seg_buffer_host = nullptr;
// 		float *decode_ptr_host = nullptr;
// 		float *decode_ptr_device = nullptr;

// 		std::unordered_map<int, std::string> labels_map;
// 		read_labels(labels_filename, labels_map);
// 		assert(kNumClass == labels_map.size());

// 		prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
// 				 &output_buffer_host, &output_seg_buffer_host,
// 				 &decode_ptr_host, &decode_ptr_device, cuda_post_process);

// 		std::string pipeline =
// 			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
// 			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
// 		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
// 		if (!cap.isOpened()) {
// 			std::cerr << "[ERROR] Failed to open camera." << std::endl;
// 			return 1;
// 		}

// 		cv::Mat frame;
// 		cv::cuda::GpuMat gpu_frame, gpu_resized, gpu_undistorted;
// 		int frame_id = 0;
// 		auto start = std::chrono::steady_clock::now();
// 		int fps_counter = 0;
// 		float fps = 0.0f;

// 		// float constant_speed = 35.0f;

// 		while (true) {
// 			cap >> frame;
// 			if (frame.empty()) break;

// 			gpu_frame.upload(frame);
// 			cv::cuda::remap(gpu_frame, gpu_undistorted, gpu_map1, gpu_map2, cv::INTER_LINEAR);
// 			cv::cuda::resize(gpu_undistorted, gpu_resized, cv::Size(320, 320));

// 			cv::Mat resized;
// 			gpu_resized.download(resized);
// 			std::vector<cv::Mat> img_batch = {resized};
// 			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

// 			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
// 				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

// 			std::vector<std::vector<Detection>> res_batch;
// 			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
// 			auto &res = res_batch[0];

// 			std::vector<Detection> lane_detections;
// 			for (const auto &det : res)
// 				if (det.class_id == 1) lane_detections.push_back(det);

// 			cv::Mat merged_lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);

// 			float pid_angle = jetracer::pid::PIDexecute_fast(merged_lane_mask);
// 			// Se o angulo for muito pequeno, ignorar
// 			if (pid_angle < 0.10f && pid_angle > -0.10f) {
// 				pid_angle = 0.0f;
// 			}
// 			jetracer.smooth_steering(static_cast<int>(pid_angle), 5);

// 			// jetracer.set_speed(constant_speed, pid_angle);

// 			fps_counter++;
// 			auto now = std::chrono::steady_clock::now();
// 			auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
// 			if (elapsed >= 1) {
// 				fps = fps_counter / (float)elapsed;
// 				std::cout << "FPS: " << fps << std::endl;
// 				start = now;
// 				fps_counter = 0;
// 			}

// 			frame_id++;
// 			if (cv::waitKey(1) == 27) break;
// 		}

// 		jetracer.stop();
// 		cap.release();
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

// 		std::cout << "Finished" << std::endl;
// 		return 0;
// 	} catch (const std::exception &e) {
// 		std::cerr << "[ERROR] " << e.what() << std::endl;
// 		if (jetracer_ptr) jetracer_ptr->stop();
// 		return 1;
// 	}
// }

/*
TERMINAL DESTINO
gst-launch-1.0 udpsrc port=5000 caps="application/x-rtp, encoding-name=H264" ! \
rtph264depay ! avdec_h264 ! videoconvert ! autovideosink
*/

#include "cuda_utils.h"
#include "model.h"
#include "config.h"
#include "postprocess.h"
#include "preprocess.h"
#include "logging.h"
#include "utils.h"
#include "jetracer/pid_controller.hpp"
#include "jetracer/jetracer.hpp"
#include "jetracer/computer_vision.hpp"
#include "jetracer/yolo_infer.hpp"
#include "jetracer/gpu_mask.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include "logging.h"

namespace fs = std::filesystem;
using namespace nvinfer1;
Logger gLogger;

const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

jetracer::control::JetRacer *jetracer_ptr = nullptr;

void signal_handler(int)
{
	std::cout << "\n[!] Ctrl+C detected. Stopping the JetRacer..." << std::endl;
	if (jetracer_ptr)
		jetracer_ptr->stop();
	// exit(0);
	std::_Exit(0);
}

int main()
{
	std::cout << "=== PID + YOLOv8 segmentation (GPU Optimized) ===" << std::endl;
	fs::create_directories("outputs/overlay/");
	fs::create_directories("outputs/mask/");

	try
	{
		jetracer::control::JetRacer jetracer(0x40, 0x60);
		jetracer_ptr = &jetracer;
		signal(SIGINT, signal_handler);
		jetracer.start();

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

		std::string pipeline =
			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
		if (!cap.isOpened())
		{
			std::cerr << "[ERROR] Failed to open camera." << std::endl;
			return 1;
		}

		// === VIDEO STREAMING SETUP ===
		std::string remote_ip = "100.124.102.80";
		int port = 5000;
		cv::VideoWriter writer(
			"appsrc ! videoconvert ! x264enc tune=zerolatency bitrate=500 speed-preset=superfast ! "
			"rtph264pay ! udpsink host=" +
				remote_ip + " port=" + std::to_string(port) + " sync=false",
			cv::CAP_GSTREAMER, 0, 30, cv::Size(320, 320), true);
		if (!writer.isOpened())
		{
			std::cerr << "[ERROR] Failed to open GStreamer VideoWriter (UDP)." << std::endl;
			return 1;
		}

		cv::Mat frame;
		cv::cuda::GpuMat gpu_frame, gpu_resized, gpu_undistorted;
		int frame_id = 0;
		auto start = std::chrono::steady_clock::now();
		int fps_counter = 0;
		float fps = 0.0f;

		while (true)
		{
			cap >> frame;
			if (frame.empty())
				break;

			gpu_frame.upload(frame);
			gpu_frame.copyTo(gpu_undistorted);
			cv::cuda::resize(gpu_undistorted, gpu_resized, cv::Size(320, 320));

			cv::Mat resized;
			gpu_resized.download(resized);
			std::vector<cv::Mat> img_batch = {resized};
			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

			std::vector<std::vector<Detection>> res_batch;
			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
			auto &res = res_batch[0];

			std::vector<Detection> lane_detections;
			for (const auto &det : res)
				if (det.class_id == 1)
					lane_detections.push_back(det);

			cv::Mat merged_lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
			float pid_angle = jetracer::pid::PIDexecute_fast(merged_lane_mask);
			if (pid_angle < 0.10f && pid_angle > -0.10f)
				pid_angle = 0.0f;
			jetracer.smooth_steering(static_cast<int>(pid_angle), 5);

			// === OVERLAY + STREAMING ===
			cv::Mat overlay = resized.clone();
			auto masks = process_mask(output_seg_buffer_host, kOutputSegSize, lane_detections);
			draw_mask_bbox(overlay, lane_detections, masks, labels_map);

			// Calcular e desenhar FPS
			fps_counter++;
			auto now = std::chrono::steady_clock::now();
			auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
			if (elapsed >= 1)
			{
				fps = fps_counter / (float)elapsed;
				start = now;
				fps_counter = 0;
			}
			cv::putText(overlay, "FPS: " + std::to_string(fps), cv::Point(10, 30),
						cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);

			// Diagnóstico: marca visual do centro da imagem (160,160)
			cv::circle(overlay, cv::Point(overlay.cols / 2, overlay.rows / 2), 4, cv::Scalar(0, 255, 255), -1);

			writer.write(overlay); // Envia overlay com bbox + FPS

			frame_id++;
			if (cv::waitKey(1) == 27)
				break;
		}

		jetracer.stop();
		cap.release();
		writer.release();
		cv::destroyAllWindows();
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

		std::cout << "Finished" << std::endl;
		return 0;
	}
	catch (const std::exception &e)
	{
		std::cerr << "[ERROR] " << e.what() << std::endl;
		if (jetracer_ptr)
			jetracer_ptr->stop();
		return 1;
	}
}

// 100.124.102.80 tpad

// Path: yolov8/main.cpp Using CSI camera
// main_with_drivable.cpp
// YOLOv8 + PID + Lane + Drivable Area

// #include "jetracer/pid_controller.hpp"
// #include "jetracer/jetracer.hpp"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include <opencv2/opencv.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <chrono>
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
// #include "cuda_utils.h"
// #include "logging.h"
// #include "model.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "utils.h"
// #include <filesystem>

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
// 	std::cout << "=== PID + YOLOv8 segmentation (Lane + Drivable) ===" << std::endl;
// 	fs::create_directories("outputs/overlay/");
// 	fs::create_directories("outputs/mask/");

// 	try {
// 		cv::Mat cameraMatrix, distCoeffs;
// 		cv::FileStorage fs("/home/jetson/calibration_camera/calibration.yml", cv::FileStorage::READ);
// 		if (!fs.isOpened()) {
// 			std::cerr << "[ERROR] Not able to open calibration file." << std::endl;
// 			return -1;
// 		}
// 		fs["CameraMatrix"] >> cameraMatrix;
// 		fs["DistCoeffs"] >> distCoeffs;
// 		fs.release();

// 		jetracer::control::JetRacer jetracer(0x40, 0x60);
// 		jetracer_ptr = &jetracer;
// 		signal(SIGINT, signal_handler);
// 		jetracer.start();

// 		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
// 		std::string cuda_post_process = "c";
// 		std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
// 		cudaSetDevice(kGpuId);

// 		IRuntime *runtime = nullptr;
// 		ICudaEngine *engine = nullptr;
// 		IExecutionContext *context = nullptr;
// 		deserialize_engine(engine_name, &runtime, &engine, &context);

// 		cudaStream_t stream;
// 		CUDA_CHECK(cudaStreamCreate(&stream));
// 		cuda_preprocess_init(kMaxInputImageSize);

// 		float *device_buffers[3];
// 		float *output_buffer_host = nullptr;
// 		float *output_seg_buffer_host = nullptr;
// 		float *decode_ptr_host = nullptr;
// 		float *decode_ptr_device = nullptr;

// 		std::unordered_map<int, std::string> labels_map;
// 		read_labels(labels_filename, labels_map);

// 		std::cout << "[DEBUG] Classes lidas: " << labels_map.size() << std::endl;
// 		// return 1;

// 		assert(kNumClass == labels_map.size());

// 		prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
// 					 &output_buffer_host, &output_seg_buffer_host,
// 					 &decode_ptr_host, &decode_ptr_device, cuda_post_process);

// 		std::string pipeline =
// 			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
// 			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
// 		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
// 		if (!cap.isOpened()) {
// 			std::cerr << "[ERROR] Failed to open camera." << std::endl;
// 			return 1;
// 		}

// 		cv::Mat frame, undistorted;
// 		int frame_id = 0;
// 		auto start = std::chrono::steady_clock::now();
// 		int fps_counter = 0;
// 		float fps = 0.0f;

// 		float constant_speed = 35.0f;

// 		while (true) {
// 			cap >> frame;
// 			if (frame.empty()) break;

// 			cv::resize(frame, frame, cv::Size(320, 320));
// 			cv::undistort(frame, undistorted, cameraMatrix, distCoeffs);

// 			std::vector<cv::Mat> img_batch = {undistorted};
// 			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);
// 			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
// 				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

// 			std::vector<std::vector<Detection>> res_batch;
// 			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
// 			auto &res = res_batch[0];

// 			int class_id_lane = 1;
// 			int class_id_drivable = 0;
// 			std::vector<Detection> lane_detections, drivable_detections;
// 			for (const auto &det : res) {
// 				if (det.class_id == class_id_lane) lane_detections.push_back(det);
// 				else if (det.class_id == class_id_drivable) drivable_detections.push_back(det);
// 			}

// 			auto lane_masks = process_mask(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 			auto drivable_masks = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);

// 			cv::Mat merged_lane_mask = cv::Mat::zeros(kInputH, kInputW, CV_8UC1);
// 			for (const auto &mask : lane_masks) {
// 				cv::Mat bin;
// 				cv::threshold(mask, bin, 0.5, 255, cv::THRESH_BINARY);
// 				bin.convertTo(bin, CV_8UC1);
// 				cv::resize(bin, bin, merged_lane_mask.size());
// 				cv::bitwise_or(merged_lane_mask, bin, merged_lane_mask);
// 			}

// 			cv::Mat merged_drivable_mask = cv::Mat::zeros(kInputH, kInputW, CV_8UC1);
// 			for (const auto &mask : drivable_masks) {
// 				cv::Mat bin;
// 				cv::threshold(mask, bin, 0.5, 255, cv::THRESH_BINARY);
// 				bin.convertTo(bin, CV_8UC1);
// 				cv::resize(bin, bin, merged_drivable_mask.size());
// 				cv::bitwise_or(merged_drivable_mask, bin, merged_drivable_mask);
// 			}

// 			cv::Mat full_mask;
// 			cv::bitwise_or(merged_lane_mask, merged_drivable_mask, full_mask);

// 			cv::Mat color_lane_mask, color_drivable_mask;
// 			cv::applyColorMap(merged_lane_mask, color_lane_mask, cv::COLORMAP_JET);
// 			cv::applyColorMap(merged_drivable_mask, color_drivable_mask, cv::COLORMAP_HOT);

// 			cv::resize(color_lane_mask, color_lane_mask, undistorted.size());
// 			cv::resize(color_drivable_mask, color_drivable_mask, undistorted.size());

// 			cv::Mat display_overlay, display_overlay_drivable;
// 			cv::addWeighted(undistorted, 1.0, color_lane_mask, 0.5, 0.0, display_overlay);
// 			cv::addWeighted(undistorted, 1.0, color_drivable_mask, 0.5, 0.0, display_overlay_drivable);

// //			std::ostringstream overlay_name, drivable_name, fullmask_name;
// //			overlay_name << "outputs/overlay/overlay_lane_" << std::setfill('0') << std::setw(4) << frame_id << ".png";
// //			drivable_name << "outputs/overlay/overlay_drivable_" << std::setfill('0') << std::setw(4) << frame_id << ".png";
// //			fullmask_name << "outputs/mask/full_mask_" << std::setfill('0') << std::setw(4) << frame_id << ".png";

// 			//cv::imwrite(overlay_name.str(), display_overlay);
// 			//cv::imwrite(drivable_name.str(), display_overlay_drivable);
// 			//cv::imwrite(fullmask_name.str(), full_mask);

// 			//cv::imshow("Drivable Overlay", display_overlay_drivable);

// 			std::ostringstream name_stream;
// 			name_stream << "frame_" << std::setfill('0') << std::setw(4) << frame_id << ".jpg";

// 			float pid_angle = jetracer::pid::PIDexecute(merged_lane_mask.clone(), name_stream.str());
// 			jetracer.smooth_steering(static_cast<int>(pid_angle), 5);
// 			jetracer.set_speed(constant_speed, pid_angle);

// 			fps_counter++;
// 			auto now = std::chrono::steady_clock::now();
// 			auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
// 			if (elapsed >= 1) {
// 				fps = fps_counter / (float)elapsed;
// 				std::cout << "FPS: " << fps << std::endl;
// 				start = now;
// 				fps_counter = 0;
// 			}

// 			frame_id++;
// 			if (cv::waitKey(1) == 27) break;
// 		}

// 		jetracer.stop();
// 		cap.release();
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

// 		std::cout << "Finished" << std::endl;
// 		return 0;
// 	}
// 	catch (const std::exception &e) {
// 		std::cerr << "[ERROR] " << e.what() << std::endl;
// 		if (jetracer_ptr)
// 			jetracer_ptr->stop();
// 		return 1;
// 	}
// }

/*
// Path: yolov8/main.cpp Using CSI camera
// main_with_drivable.cpp
// Tentativa de identificar um objeto na drivable area e parar

#include "jetracer/pid_controller.hpp"
#include "jetracer/jetracer.hpp"
#include "jetracer/computer_vision.hpp"
#include "jetracer/yolo_infer.hpp"
#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include "cuda_utils.h"
#include "logging.h"
#include "model.h"
#include "postprocess.h"
#include "preprocess.h"
#include "utils.h"
#include <filesystem>

namespace fs = std::filesystem;
using namespace nvinfer1;
Logger gLogger;

const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

jetracer::control::JetRacer *jetracer_ptr = nullptr;

void signal_handler(int)
{
	std::cout << "\n[!] Ctrl+C detected. Stopping the JetRacer..." << std::endl;
	if (jetracer_ptr)
		jetracer_ptr->stop();
	std::_Exit(0);
}

int main()
{
	std::cout << "=== PID + YOLOv8 segmentation (Lane + Drivable + Obstacle) ===" << std::endl;
	fs::create_directories("outputs/overlay/");
	fs::create_directories("outputs/mask/");

	try {
		cv::Mat cameraMatrix, distCoeffs;
		cv::FileStorage fs("/home/jetson/calibration_camera/calibration.yml", cv::FileStorage::READ);
		if (!fs.isOpened()) {
			std::cerr << "[ERROR] Not able to open calibration file." << std::endl;
			return -1;
		}
		fs["CameraMatrix"] >> cameraMatrix;
		fs["DistCoeffs"] >> distCoeffs;
		fs.release();

		jetracer::control::JetRacer jetracer(0x40, 0x60);
		jetracer_ptr = &jetracer;
		signal(SIGINT, signal_handler);
		jetracer.start();

		std::string engine_name = "/home/jetson/models_/20250625_best_15class.engine";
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

		std::string pipeline =
			"nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
			"nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
		cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
		if (!cap.isOpened()) {
			std::cerr << "[ERROR] Failed to open camera." << std::endl;
			return 1;
		}

		cv::Mat frame, undistorted;
		int frame_id = 0;
		auto start = std::chrono::steady_clock::now();
		int fps_counter = 0;
		float fps = 0.0f;

		while (true) {
			cap >> frame;
			if (frame.empty()) break;

			cv::resize(frame, frame, cv::Size(320, 320));
			cv::undistort(frame, undistorted, cameraMatrix, distCoeffs);

			std::vector<cv::Mat> img_batch = {undistorted};
			cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);
			infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
				  decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

			std::vector<std::vector<Detection>> res_batch;
			batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
			auto &res = res_batch[0];

			int class_id_lane = 3;
			int class_id_drivable = 12;
			std::vector<Detection> lane_detections, drivable_detections;
			for (const auto &det : res) {
				if (det.class_id == class_id_lane) lane_detections.push_back(det);
				else if (det.class_id == class_id_drivable) drivable_detections.push_back(det);
			}

			auto lane_masks = process_mask(output_seg_buffer_host, kOutputSegSize, lane_detections);
			auto drivable_masks = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);

			cv::Mat merged_lane_mask = cv::Mat::zeros(kInputH, kInputW, CV_8UC1);
			for (const auto &mask : lane_masks) {
				cv::Mat bin;
				cv::threshold(mask, bin, 0.5, 255, cv::THRESH_BINARY);
				bin.convertTo(bin, CV_8UC1);
				cv::resize(bin, bin, merged_lane_mask.size());
				cv::bitwise_or(merged_lane_mask, bin, merged_lane_mask);
			}

			cv::Mat merged_drivable_mask = cv::Mat::zeros(kInputH, kInputW, CV_8UC1);
			for (const auto &mask : drivable_masks) {
				cv::Mat bin;
				cv::threshold(mask, bin, 0.5, 255, cv::THRESH_BINARY);
				bin.convertTo(bin, CV_8UC1);
				cv::resize(bin, bin, merged_drivable_mask.size());
				cv::bitwise_or(merged_drivable_mask, bin, merged_drivable_mask);
			}

			cv::Mat full_mask;
			cv::bitwise_or(merged_lane_mask, merged_drivable_mask, full_mask);

			// --- Morphology to clean noise ---
			cv::Mat cleaned_mask;
			cv::morphologyEx(full_mask, cleaned_mask, cv::MORPH_OPEN,
				cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

			// --- ROI inferior para evitar falsos positivos ---
			cv::Rect roi(0, cleaned_mask.rows * 2 / 3, cleaned_mask.cols, cleaned_mask.rows / 3);
			cv::Mat roi_mask = cleaned_mask(roi);

			// --- Detecta objetos obstruindo a ROI ---
			std::vector<std::vector<cv::Point>> contours;
			cv::findContours(roi_mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

			bool stop_requested = false;
			for (const auto &det : res) {
				std::string label = labels_map[det.class_id];
				if (label == "stop sign" || label == "cone") {
					cv::Rect obj_rect(det.bbox[0], det.bbox[1], det.bbox[2], det.bbox[3]);
					for (const auto &cnt : contours) {
						if (cv::contourArea(cnt) < 300) continue;
						cv::Rect mask_rect = cv::boundingRect(cnt);
						cv::Rect mask_rect_roi(mask_rect.x, mask_rect.y + roi.y, mask_rect.width, mask_rect.height);
						cv::Rect intersection = obj_rect & mask_rect_roi;
						if (intersection.area() > 0.3 * obj_rect.area()) {
							std::cout << "[!] Obstacle detected in drivable area!" << std::endl;
							jetracer.stop();
							stop_requested = true;
							break;
						}
					}
				}
				if (stop_requested) break;
			}

			if (!stop_requested) {
				std::ostringstream name_stream;
				name_stream << "frame_" << std::setfill('0') << std::setw(4) << frame_id << ".jpg";
				float pid_angle = jetracer::pid::PIDexecute(merged_lane_mask.clone(), name_stream.str());
				jetracer.smooth_steering(static_cast<int>(pid_angle), 5);
			}

			cv::Mat color_lane_mask, color_drivable_mask;
			cv::applyColorMap(merged_lane_mask, color_lane_mask, cv::COLORMAP_JET);
			cv::applyColorMap(merged_drivable_mask, color_drivable_mask, cv::COLORMAP_HOT);

			cv::resize(color_lane_mask, color_lane_mask, undistorted.size());
			cv::resize(color_drivable_mask, color_drivable_mask, undistorted.size());

			cv::Mat display_overlay, display_overlay_drivable;
			cv::addWeighted(undistorted, 1.0, color_lane_mask, 0.5, 0.0, display_overlay);
			cv::addWeighted(undistorted, 1.0, color_drivable_mask, 0.5, 0.0, display_overlay_drivable);

			std::ostringstream overlay_name, drivable_name, fullmask_name;
			overlay_name << "outputs/overlay/overlay_lane_" << std::setfill('0') << std::setw(4) << frame_id << ".png";
			drivable_name << "outputs/overlay/overlay_drivable_" << std::setfill('0') << std::setw(4) << frame_id << ".png";
			fullmask_name << "outputs/mask/full_mask_" << std::setfill('0') << std::setw(4) << frame_id << ".png";

			cv::imwrite(overlay_name.str(), display_overlay);
			cv::imwrite(drivable_name.str(), display_overlay_drivable);
			cv::imwrite(fullmask_name.str(), cleaned_mask);

			fps_counter++;
			auto now = std::chrono::steady_clock::now();
			auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
			if (elapsed >= 1) {
				fps = fps_counter / (float)elapsed;
				std::cout << "FPS: " << fps << std::endl;
				start = now;
				fps_counter = 0;
			}

			frame_id++;
			if (cv::waitKey(1) == 27) break;
		}

		jetracer.stop();
		cap.release();
		cv::destroyAllWindows();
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

		std::cout << "Finished" << std::endl;
		return 0;
	}
	catch (const std::exception &e) {
		std::cerr << "[ERROR] " << e.what() << std::endl;
		if (jetracer_ptr)
			jetracer_ptr->stop();
		return 1;
	}
}

*/
