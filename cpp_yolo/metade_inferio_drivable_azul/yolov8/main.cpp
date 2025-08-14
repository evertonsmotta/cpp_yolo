/*
O código atual não restringe a detecção de obstáculo à área entre as faixas da pista. Ele simplesmente analisa a metade inferior da máscara drivable_mask, e considera como obstáculo qualquer pixel que não seja “drivable” nessa região, mesmo que esteja fora da pista (fora da faixa azul clara que você visualiza).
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
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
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
	std::cout << "=== PID + YOLOv8 segmentation (GPU Optimized) ===" << std::endl;
	fs::create_directories("outputs/overlay/");

	bool emergency = false;
	auto last_clear_time = std::chrono::steady_clock::now();
	const int resume_delay_sec = 2;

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
		int fps = 0;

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

			std::vector<Detection> lane_detections, drivable_detections;
			for (const auto &det : res)
			{
				if (det.class_id == 0)
					drivable_detections.push_back(det);
				if (det.class_id == 1)
					lane_detections.push_back(det);
			}

			cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
			cv::cuda::GpuMat gpu_lane_mask;
			gpu_lane_mask.upload(lane_mask);
			cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
			cv::Mat cleaned_lane_mask;
			gpu_cleaned_lane.download(cleaned_lane_mask);

			auto [pid_angle, overlay] = jetracer::pid::PIDexecute(cleaned_lane_mask, fps);
			if (std::abs(pid_angle) < 0.5f)
				pid_angle = 0.0f;

			bool danger = false;

			// === EMERGENCY CHECK USING DRIVABLE MASK ===
			cv::Mat drivable_mask;
			if (!drivable_detections.empty())
			{
				auto drivable = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);
				drivable_mask = drivable[0];

				cv::Mat lower = drivable_mask(cv::Range(drivable_mask.rows / 2, drivable_mask.rows), cv::Range::all());
				lower.convertTo(lower, CV_8UC1, 255.0);
				cv::threshold(lower, lower, 127, 255, cv::THRESH_BINARY);

				int obstacle_pixels = cv::countNonZero(255 - lower);
				std::cout << "[DEBUG] Obstacle pixels in danger zone: " << obstacle_pixels << std::endl;

				// Visualizar zona drivable em azul semi-transparente
				cv::Mat visual = cv::Mat::zeros(drivable_mask.size(), CV_8UC3);
				cv::Mat lower_color = visual(cv::Range(drivable_mask.rows / 2, drivable_mask.rows), cv::Range::all());

				for (int y = 0; y < lower.rows; ++y)
				{
					for (int x = 0; x < lower.cols; ++x)
					{
						if (lower.at<uchar>(y, x) == 255)
							lower_color.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 150, 100); // azul
					}
				}

				// Combina com transparência
				cv::addWeighted(overlay, 0.6, visual, 0.7, 0.0, overlay);

				if (obstacle_pixels > 300)
				{
					danger = true;
					std::cout << "[!] Obstacle in drivable path. Reversing. Use negative speed!" << std::endl;
					// jetracer.set_speed(-5, 0);
					emergency = true;
					last_clear_time = std::chrono::steady_clock::now();
				}
			}

			if (!danger)
			{
				auto now = std::chrono::steady_clock::now();
				auto time_since_clear = std::chrono::duration_cast<std::chrono::seconds>(now - last_clear_time).count();
				if (emergency && time_since_clear >= resume_delay_sec)
				{
					std::cout << "[✓] Path cleared. Resuming." << std::endl;
					emergency = false;
				}
				if (!emergency)
				{
					jetracer.smooth_steering(static_cast<int>(pid_angle), 5);
				}
			}

			fps_counter++;
			auto now = std::chrono::steady_clock::now();
			auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
			if (elapsed >= 1)
			{
				fps = fps_counter / (float)elapsed;
				start = now;
				fps_counter = 0;
			}

			writer.write(overlay);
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
