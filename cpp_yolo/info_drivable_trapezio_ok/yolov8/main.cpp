/*
O codigo a seguir captura imagens da câmera CSI usando GStreamer, faz inferência com YOLOv8-seg (modelo .engine).
- Salva a máscara da classe "lane" na metade inferior da imagem como imagem binária (.png) em outputs/overlay/.
- Salva a máscara da classe "drivable" na metade inferior da imagem como imagem binária (.png) em outputs/drivable/.
- Exibe as imagens com a ROI trapezoidal em tempo real.
*/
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
					// Aqui você pode parar ou desacelerar o carro
					jetracer.set_speed(-5, 0); // Exemplo: parar
				}
				else
				{
					// Não há obstrução, acelere o carro
					// Exemplo: aceleração constante
					jetracer.set_speed(30, 0); // Ajuste o valor conforme necessário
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

// /*
// Usa um roi trapezoidal para extrair a área transitável e a máscara de faixas da metade inferior dos frames captados. Salva 5 imagens
// PNGs salvos em tpad 250724_yolov8seg/09
// */
// #include "cuda_utils.h"
// #include "model.h"
// #include "config.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "logging.h"
// #include "utils.h"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include "jetracer/gpu_mask.hpp"
// #include <opencv2/opencv.hpp>
// #include <opencv2/cudaimgproc.hpp>
// #include <opencv2/cudawarping.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <iostream>
// #include <filesystem>
// #include <vector>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// int main()
// {
//     std::cout << "=== YOLOv8 Segmentation for Lane and Drivable Area Masks ===" << std::endl;

//     // Create output directories
//     fs::create_directories("outputs/lanes/");
//     fs::create_directories("outputs/drivable/");
//     fs::create_directories("outputs/roi_debug/");

//     try
//     {
//         // Initialize CUDA and TensorRT
//         std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
//         std::string cuda_post_process = "c";
//         std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
//         cudaSetDevice(kGpuId);

//         IRuntime *runtime = nullptr;
//         ICudaEngine *engine = nullptr;
//         IExecutionContext *context = nullptr;
//         deserialize_engine(engine_name, &runtime, &engine, &context);

//         cudaStream_t stream;
//         CUDA_CHECK(cudaStreamCreate(&stream));
//         cuda_preprocess_init(kMaxInputImageSize);

//         float *device_buffers[3];
//         float *output_buffer_host = nullptr;
//         float *output_seg_buffer_host = nullptr;
//         float *decode_ptr_host = nullptr;
//         float *decode_ptr_device = nullptr;

//         std::unordered_map<int, std::string> labels_map;
//         read_labels(labels_filename, labels_map);
//         assert(kNumClass == labels_map.size());

//         prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
//                        &output_buffer_host, &output_seg_buffer_host,
//                        &decode_ptr_host, &decode_ptr_device, cuda_post_process);

//         // Initialize camera
//         std::string pipeline =
//             "nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
//             "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
//         cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
//         if (!cap.isOpened())
//         {
//             std::cerr << "[ERROR] Failed to open camera." << std::endl;
//             return 1;
//         }

//         // Create trapezoidal ROI mask (320x320)
//         cv::Mat roi_mask = cv::Mat::zeros(320, 320, CV_8UC1);
//         std::vector<cv::Point> trapezoid = {
//             cv::Point(80, 160),   // top-left
//             cv::Point(240, 160),  // top-right
//             cv::Point(320, 320),  // bottom-right
//             cv::Point(0, 320)     // bottom-left
//         };
//         cv::fillConvexPoly(roi_mask, trapezoid, cv::Scalar(255));

//         cv::Mat frame;
//         cv::cuda::GpuMat gpu_frame, gpu_resized;
//         int frame_id = 0;
//         int lane_count = 0;
//         int drivable_count = 0;
//         const int max_images = 5;

//         while (true)
//         {
//             cap >> frame;
//             if (frame.empty())
//                 break;

//             // Preprocess
//             gpu_frame.upload(frame);
//             cv::cuda::resize(gpu_frame, gpu_resized, cv::Size(320, 320));
//             cv::Mat resized;
//             gpu_resized.download(resized);
//             std::vector<cv::Mat> img_batch = {resized};
//             cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

//             // ROI Debug visualization
//             cv::Mat debug_frame = resized.clone();
//             cv::polylines(debug_frame, trapezoid, true, cv::Scalar(0, 0, 255), 2);
//             cv::imwrite("outputs/roi_debug/frame_with_roi_" + std::to_string(frame_id) + ".png", debug_frame);

//             cv::Mat mask_color = cv::Mat::zeros(resized.size(), CV_8UC3);
//             std::vector<std::vector<cv::Point>> poly = {trapezoid};
//             cv::fillPoly(mask_color, poly, cv::Scalar(0, 0, 255));
//             cv::Mat overlay;
//             cv::addWeighted(resized, 0.7, mask_color, 0.3, 0.0, overlay);
//             cv::imwrite("outputs/roi_debug/frame_with_roi_overlay_" + std::to_string(frame_id) + ".png", overlay);

//             // Run inference
//             infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
//                   decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

//             std::vector<std::vector<Detection>> res_batch;
//             batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
//             auto &res = res_batch[0];

//             std::vector<Detection> lane_detections, drivable_detections;
//             for (const auto &det : res)
//             {
//                 if (det.class_id == 0 && det.conf > 0.5f)
//                     drivable_detections.push_back(det);
//                 if (det.class_id == 1 && det.conf > 0.5f)
//                     lane_detections.push_back(det);
//             }

//             // Lane
//             if (lane_count < max_images && !lane_detections.empty())
//             {
//                 cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
//                 cv::cuda::GpuMat gpu_lane_mask;
//                 gpu_lane_mask.upload(lane_mask);
//                 cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
//                 cv::Mat cleaned_lane_mask;
//                 gpu_cleaned_lane.download(cleaned_lane_mask);

//                 cv::Mat lower_lane = cleaned_lane_mask(cv::Range(160, 320), cv::Range::all());
//                 lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
//                 cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);

//                 cv::imwrite("outputs/lanes/lane_mask_" + std::to_string(frame_id) + ".png", lower_lane);
//                 lane_count++;
//                 std::cout << "[INFO] Saved lane mask " << lane_count << "/5" << std::endl;
//             }

//             // Drivable with ROI
//             if (drivable_count < max_images && !drivable_detections.empty())
//             {
//                 auto drivable = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);
//                 cv::Mat drivable_mask = drivable[0];

//                 cv::Mat lower_drivable = drivable_mask(cv::Range(160, 320), cv::Range::all());
//                 lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
//                 cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);

//                 // Aplicar ROI
//                 cv::Mat roi_mask_lower = roi_mask(cv::Range(160, 320), cv::Range::all());
//                 cv::Mat drivable_roi;
//                 cv::bitwise_and(lower_drivable, roi_mask_lower, drivable_roi);

//                 cv::imwrite("outputs/drivable/drivable_roi_" + std::to_string(frame_id) + ".png", drivable_roi);
//                 drivable_count++;
//                 std::cout << "[INFO] Saved drivable ROI mask " << drivable_count << "/5" << std::endl;
//             }

//             frame_id++;

// 			// Show in real time
//             cv::imshow("Frame with ROI", debug_frame);
//             cv::imshow("ROI Overlay", overlay);

//             int key = cv::waitKey(1);
//             if (key == 27) break;         // ESC para sair
//             else if (key == 32) cv::waitKey(0);  // espaço para pausar
//         }

//         // Cleanup
//         cap.release();
//         cudaStreamDestroy(stream);
//         CUDA_CHECK(cudaFree(device_buffers[0]));
//         CUDA_CHECK(cudaFree(device_buffers[1]));
//         CUDA_CHECK(cudaFree(device_buffers[2]));
//         CUDA_CHECK(cudaFree(decode_ptr_device));
//         delete[] decode_ptr_host;
//         delete[] output_buffer_host;
//         delete[] output_seg_buffer_host;
//         delete context;
//         delete engine;
//         delete runtime;
//         cuda_preprocess_destroy();

//         std::cout << "Finished saving " << lane_count << " lane masks and " << drivable_count << " drivable masks" << std::endl;
//         return 0;
//     }
//     catch (const std::exception &e)
//     {
//         std::cerr << "[ERROR] " << e.what() << std::endl;
//         return 1;
//     }
// }

/*
Gerar e guardar duas máscaras: uma para as faixas e outra para a área transitável, ambas da metade inferior dos frames captados, com um máximo de 5 imagens guardadas para cada uma.

ESta gerando mascaras boas.
*/
// #include "cuda_utils.h"
// #include "model.h"
// #include "config.h"
// #include "postprocess.h"
// #include "preprocess.h"
// #include "logging.h"
// #include "utils.h"
// #include "jetracer/computer_vision.hpp"
// #include "jetracer/yolo_infer.hpp"
// #include "jetracer/gpu_mask.hpp"
// #include <opencv2/opencv.hpp>
// #include <opencv2/cudaimgproc.hpp>
// #include <opencv2/cudawarping.hpp>
// #include <NvInfer.h>
// #include <cuda_runtime_api.h>
// #include <iostream>
// #include <filesystem>
// #include <vector>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// int main()
// {
//     std::cout << "=== YOLOv8 Segmentation for Lane and Drivable Area Masks ===" << std::endl;

//     // Create output directories
//     fs::create_directories("outputs/lanes/");
//     fs::create_directories("outputs/drivable/");

//     try
//     {
//         // Initialize CUDA and TensorRT
//         std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
//         std::string cuda_post_process = "c";
//         std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
//         cudaSetDevice(kGpuId);

//         IRuntime *runtime = nullptr;
//         ICudaEngine *engine = nullptr;
//         IExecutionContext *context = nullptr;
//         deserialize_engine(engine_name, &runtime, &engine, &context);

//         cudaStream_t stream;
//         CUDA_CHECK(cudaStreamCreate(&stream));
//         cuda_preprocess_init(kMaxInputImageSize);

//         float *device_buffers[3];
//         float *output_buffer_host = nullptr;
//         float *output_seg_buffer_host = nullptr;
//         float *decode_ptr_host = nullptr;
//         float *decode_ptr_device = nullptr;

//         std::unordered_map<int, std::string> labels_map;
//         read_labels(labels_filename, labels_map);
//         assert(kNumClass == labels_map.size());

//         prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
//                        &output_buffer_host, &output_seg_buffer_host,
//                        &decode_ptr_host, &decode_ptr_device, cuda_post_process);

//         // Initialize camera
//         std::string pipeline =
//             "nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
//             "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
//         cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
//         if (!cap.isOpened())
//         {
//             std::cerr << "[ERROR] Failed to open camera." << std::endl;
//             return 1;
//         }

//         cv::Mat frame;
//         cv::cuda::GpuMat gpu_frame, gpu_resized;
//         int frame_id = 0;
//         int lane_count = 0;
//         int drivable_count = 0;
//         const int max_images = 5;

//         while (lane_count < max_images || drivable_count < max_images)
//         {
//             cap >> frame;
//             if (frame.empty())
//                 break;

//             // Preprocess frame
//             gpu_frame.upload(frame);
//             cv::cuda::resize(gpu_frame, gpu_resized, cv::Size(320, 320));
//             cv::Mat resized;
//             gpu_resized.download(resized);
//             std::vector<cv::Mat> img_batch = {resized};
//             cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

//             // Run inference
//             infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
//                   decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

//             // Postprocess detections
//             std::vector<std::vector<Detection>> res_batch;
//             batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
//             auto &res = res_batch[0];

//             // Separate lane and drivable detections
//             std::vector<Detection> lane_detections, drivable_detections;
//             for (const auto &det : res)
//             {
//                 if (det.class_id == 0 && det.conf > 0.5f)
//                     drivable_detections.push_back(det);
//                 if (det.class_id == 1 && det.conf > 0.5f)
//                     lane_detections.push_back(det);
//             }

//             // Generate and save lane mask
//             if (lane_count < max_images && !lane_detections.empty())
//             {
//                 cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
//                 cv::cuda::GpuMat gpu_lane_mask;
//                 gpu_lane_mask.upload(lane_mask);
//                 cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
//                 cv::Mat cleaned_lane_mask;
//                 gpu_cleaned_lane.download(cleaned_lane_mask);

//                 // Extract lower half
//                 cv::Mat lower_lane = cleaned_lane_mask(cv::Range(cleaned_lane_mask.rows / 2, cleaned_lane_mask.rows), cv::Range::all());
//                 lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
//                 cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);

//                 // Save lane mask
//                 cv::imwrite("outputs/lanes/lane_mask_" + std::to_string(frame_id) + ".png", lower_lane);
//                 lane_count++;
//                 std::cout << "[INFO] Saved lane mask " << lane_count << "/5" << std::endl;
//             }

//             // Generate and save drivable mask
//             if (drivable_count < max_images && !drivable_detections.empty())
//             {
//                 auto drivable = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);
//                 cv::Mat drivable_mask = drivable[0];

//                 // Extract lower half
//                 cv::Mat lower_drivable = drivable_mask(cv::Range(drivable_mask.rows / 2, drivable_mask.rows), cv::Range::all());
//                 lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
//                 cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);

//                 // Save drivable mask
//                 cv::imwrite("outputs/drivable/drivable_mask_" + std::to_string(frame_id) + ".png", lower_drivable);
//                 drivable_count++;
//                 std::cout << "[INFO] Saved drivable mask " << drivable_count << "/5" << std::endl;
//             }

//             frame_id++;
//             if (cv::waitKey(1) == 27)
//                 break;
//         }

//         // Cleanup
//         cap.release();
//         cudaStreamDestroy(stream);
//         CUDA_CHECK(cudaFree(device_buffers[0]));
//         CUDA_CHECK(cudaFree(device_buffers[1]));
//         CUDA_CHECK(cudaFree(device_buffers[2]));
//         CUDA_CHECK(cudaFree(decode_ptr_device));
//         delete[] decode_ptr_host;
//         delete[] output_buffer_host;
//         delete[] output_seg_buffer_host;
//         delete context;
//         delete engine;
//         delete runtime;
//         cuda_preprocess_destroy();

//         std::cout << "Finished saving " << lane_count << " lane masks and " << drivable_count << " drivable masks" << std::endl;
//         return 0;
//     }
//     catch (const std::exception &e)
//     {
//         std::cerr << "[ERROR] " << e.what() << std::endl;
//         return 1;
//     }
// }

/*
Capturar a imagem da câmera CSI usando GStreamer.
Fazer inferência com YOLOv8-seg (modelo .engine).
Gerar apenas a máscara da classe "lane" na metade inferior da imagem.
Salvar essa máscara como imagem binária (.png) em outputs/overlay/.
*/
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
// #include <chrono>
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
// #include <filesystem>

// namespace fs = std::filesystem;
// using namespace nvinfer1;

// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// int main()
// {
// 	std::cout << "=== Lane Mask Extractor ===" << std::endl;
// 	fs::create_directories("outputs/overlay/");

// 	try
// 	{
// 		std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
// 		std::string cuda_post_process = "c";
// 		cudaSetDevice(kGpuId);

// 		IRuntime* runtime = nullptr;
// 		ICudaEngine* engine = nullptr;
// 		IExecutionContext* context = nullptr;
// 		deserialize_engine(engine_name, &runtime, &engine, &context);

// 		cudaStream_t stream;
// 		CUDA_CHECK(cudaStreamCreate(&stream));
// 		cuda_preprocess_init(kMaxInputImageSize);

// 		float* device_buffers[3];
// 		float* output_buffer_host = nullptr;
// 		float* output_seg_buffer_host = nullptr;
// 		float* decode_ptr_host = nullptr;
// 		float* decode_ptr_device = nullptr;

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

// 		int frame_id = 0;
// 		cv::Mat frame;
// 		cv::cuda::GpuMat gpu_frame, gpu_resized;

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

// 			infer(*context, stream, (void**)device_buffers,
// 				  output_buffer_host, output_seg_buffer_host,
// 				  1, decode_ptr_host, decode_ptr_device,
// 				  engine->getBindingDimensions(1).d[0], cuda_post_process);

// 			// Gerar máscara da classe 'lane' (id=1)
// 			std::vector<Detection> lane_detections;
// 			Detection lane_dummy;
// 			lane_dummy.class_id = 1;
// 			lane_dummy.conf = 1.0f;
// 			lane_detections.push_back(lane_dummy);

// 			cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);

// 			// Cortar apenas a metade inferior
// 			cv::Mat lower_half = lane_mask(cv::Range(lane_mask.rows / 2, lane_mask.rows), cv::Range::all());

// 			// Salvar a imagem binária (valores: 0 ou 1) como .png (0 ou 255)
// 			cv::Mat binarized;
// 			lower_half.convertTo(binarized, CV_8UC1, 255.0);
// 			std::string filename = "outputs/overlay/lane_mask_" + std::to_string(frame_id) + ".png";
// 			cv::imwrite(filename, binarized);
// 			std::cout << "[+] Saved: " << filename << std::endl;

// 			frame_id++;

// 			if (cv::waitKey(1) == 27) break; // ESC para sair
// 		}

// 		// Cleanup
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

// 		std::cout << "[✓] Finalizado." << std::endl;
// 		return 0;
// 	}
// 	catch (const std::exception& e)
// 	{
// 		std::cerr << "[ERROR] " << e.what() << std::endl;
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
// #include <chrono>
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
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
// 	std::cout << "=== PID + YOLOv8 segmentation (GPU Optimized) ===" << std::endl;
// 	fs::create_directories("outputs/overlay/");
// 	fs::create_directories("outputs/debug/");

// 	bool emergency = false;
// 	auto last_clear_time = std::chrono::steady_clock::now();
// 	const int resume_delay_sec = 2;

// 	try
// 	{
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

// 		cv::Mat frame;
// 		cv::cuda::GpuMat gpu_frame, gpu_resized, gpu_undistorted;
// 		int frame_id = 0;
// 		auto start = std::chrono::steady_clock::now();
// 		int fps_counter = 0;
// 		int fps = 0;

// 		while (true)
// 		{
// 			cap >> frame;
// 			if (frame.empty())
// 				break;

// 			gpu_frame.upload(frame);
// 			gpu_frame.copyTo(gpu_undistorted);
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

// 			std::vector<Detection> lane_detections, drivable_detections;
// 			for (const auto &det : res)
// 			{
// 				std::cout << "[DEBUG] Detected class_id: " << det.class_id << ", confidence: " << det.conf << std::endl;
// 				if (det.class_id == 0 && det.conf > 0.5f)
// 					drivable_detections.push_back(det);
// 				if (det.class_id == 1 && det.conf > 0.5f)
// 					lane_detections.push_back(det);
// 			}

// 			cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
// 			cv::cuda::GpuMat gpu_lane_mask;
// 			gpu_lane_mask.upload(lane_mask);
// 			cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
// 			cv::Mat cleaned_lane_mask;
// 			gpu_cleaned_lane.download(cleaned_lane_mask);

// 			auto [pid_angle, overlay] = jetracer::pid::PIDexecute(cleaned_lane_mask, fps);
// 			if (std::abs(pid_angle) < 0.5f)
// 				pid_angle = 0.0f;

// 			// === Lógica de emergência baseada na interseção entre faixa e área trafegável ===
// 			auto drivable = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);
// 			cv::Mat drivable_mask = drivable[0];
// 			cv::imwrite("outputs/debug/drivable_mask_" + std::to_string(frame_id) + ".png", drivable_mask * 255);

// 			cv::Mat lower_lane = cleaned_lane_mask(cv::Range(cleaned_lane_mask.rows / 2, cleaned_lane_mask.rows), cv::Range::all());
// 			cv::Mat lower_drivable = drivable_mask(cv::Range(drivable_mask.rows / 2, drivable_mask.rows), cv::Range::all());

// 			// Normalização explícita para evitar falhas no bitwise
// 			lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
// 			lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
// 			cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);
// 			cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);

// 			// Interseção das regiões trafegáveis e dentro da faixa
// 			cv::Mat masked_region;
// 			cv::bitwise_and(lower_lane, lower_drivable, masked_region);
// 			cv::imwrite("outputs/debug/masked_region_" + std::to_string(frame_id) + ".png", masked_region);

// 			// Contagem de pixels
// 			int total_pixels = masked_region.total();
// 			int safe_pixels = cv::countNonZero(masked_region);
// 			int danger_pixels = total_pixels - safe_pixels;
// 			float danger_ratio = static_cast<float>(danger_pixels) / total_pixels;

// 			std::cout << "[DEBUG] Safe pixels: " << safe_pixels << ", Danger pixels: " << danger_pixels
// 					  << ", Danger ratio: " << danger_ratio << std::endl;

// 			// Visualização da zona trafegável entre as faixas
// 			cv::Mat visual = cv::Mat::zeros(lower_drivable.size(), CV_8UC3);
// 			for (int y = 0; y < visual.rows; ++y)
// 			{
// 				for (int x = 0; x < visual.cols; ++x)
// 				{
// 					if (masked_region.at<uchar>(y, x) == 255)
// 						visual.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 150, 100); // azul
// 				}
// 			}
// 			cv::Mat overlay_lower = overlay(cv::Range(overlay.rows / 2, overlay.rows), cv::Range::all());
// 			cv::addWeighted(overlay_lower, 0.6, visual, 0.7, 0.0, overlay_lower);

// 			// Decisão de emergência
// 			if (danger_ratio > 0.3f)
// 			{
// 				std::cout << "[!] Obstacle in expected drivable area between lanes. REVERSE.\n";
// 				emergency = true;
// 				last_clear_time = std::chrono::steady_clock::now();
// 			}

// 			else
// 			{
// 				auto now = std::chrono::steady_clock::now();
// 				auto time_since_clear = std::chrono::duration_cast<std::chrono::seconds>(now - last_clear_time).count();
// 				if (emergency && time_since_clear >= resume_delay_sec)
// 				{
// 					std::cout << "[✓] Path cleared. Resuming." << std::endl;
// 					emergency = false;
// 				}
// 				if (!emergency)
// 				{
// 					try
// 					{
// 						std::cout << "Setting steering to center: " << static_cast<int>(pid_angle) << std::endl;
// 						jetracer.smooth_steering(static_cast<int>(pid_angle), 5);
// 					}
// 					catch (const std::exception &e)
// 					{
// 						std::cerr << "[ERROR] I2C failure: " << e.what() << std::endl;
// 						jetracer.stop();
// 						return 1;
// 					}
// 				}
// 			}

// 			fps_counter++;
// 			auto now = std::chrono::steady_clock::now();
// 			auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
// 			if (elapsed >= 1)
// 			{
// 				fps = fps_counter / (float)elapsed;
// 				start = now;
// 				fps_counter = 0;
// 			}

// 			writer.write(overlay);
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

// 		std::cout << "Finished" << std::endl;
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
// #include <chrono>
// #include <iostream>
// #include <fstream>
// #include <string>
// #include <vector>
// #include <filesystem>

// namespace fs = std::filesystem;
// using namespace nvinfer1;
// Logger gLogger;

// const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
// const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// jetracer::control::JetRacer *jetracer_ptr = nullptr;

// void signal_handler(int)
// {
//     std::cout << "\n[!] Ctrl+C detected. Stopping the JetRacer..." << std::endl;
//     if (jetracer_ptr)
//         jetracer_ptr->stop();
//     std::_Exit(0);
// }

// int main()
// {
//     std::cout << "=== PID + YOLOv8 segmentation (GPU Optimized) ===" << std::endl;
//     fs::create_directories("outputs/overlay/");
//     fs::create_directories("outputs/debug/");

//     bool emergency = false;
//     auto last_clear_time = std::chrono::steady_clock::now();
//     const int resume_delay_sec = 2;

//     try
//     {
//         jetracer::control::JetRacer jetracer(0x40, 0x60);
//         jetracer_ptr = &jetracer;
//         signal(SIGINT, signal_handler);
//         jetracer.start();

//         std::string engine_name = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/best_202507181755.engine";
//         std::string cuda_post_process = "c";
//         std::string labels_filename = "/home/jetson/Documents/e-codes/cpp/cpp_yolo/yolov8/my_classes.txt";
//         cudaSetDevice(kGpuId);

//         IRuntime *runtime = nullptr;
//         ICudaEngine *engine = nullptr;
//         IExecutionContext *context = nullptr;
//         deserialize_engine(engine_name, &runtime, &engine, &context);

//         cudaStream_t stream;
//         CUDA_CHECK(cudaStreamCreate(&stream));
//         cuda_preprocess_init(kMaxInputImageSize);

//         float *device_buffers[3];
//         float *output_buffer_host = nullptr;
//         float *output_seg_buffer_host = nullptr;
//         float *decode_ptr_host = nullptr;
//         float *decode_ptr_device = nullptr;

//         std::unordered_map<int, std::string> labels_map;
//         read_labels(labels_filename, labels_map);
//         assert(kNumClass == labels_map.size());

//         prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2],
//                        &output_buffer_host, &output_seg_buffer_host,
//                        &decode_ptr_host, &decode_ptr_device, cuda_post_process);

//         std::string pipeline =
//             "nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=640, height=480, format=NV12, framerate=30/1 ! "
//             "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink";
//         cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
//         if (!cap.isOpened())
//         {
//             std::cerr << "[ERROR] Failed to open camera." << std::endl;
//             return 1;
//         }

//         std::string remote_ip = "100.124.102.80";
//         int port = 5000;
//         cv::VideoWriter writer(
//             "appsrc ! videoconvert ! x264enc tune=zerolatency bitrate=500 speed-preset=superfast ! "
//             "rtph264pay ! udpsink host=" +
//                 remote_ip + " port=" + std::to_string(port) + " sync=false",
//             cv::CAP_GSTREAMER, 0, 30, cv::Size(320, 320), true);
//         if (!writer.isOpened())
//         {
//             std::cerr << "[ERROR] Failed to open GStreamer VideoWriter (UDP)." << std::endl;
//             return 1;
//         }

//         cv::Mat frame;
//         cv::cuda::GpuMat gpu_frame, gpu_resized, gpu_undistorted;
//         int frame_id = 0;
//         auto start = std::chrono::steady_clock::now();
//         int fps_counter = 0;
//         int fps = 0;

//         while (true)
//         {
//             cap >> frame;
//             if (frame.empty())
//                 break;

//             gpu_frame.upload(frame);
//             gpu_frame.copyTo(gpu_undistorted);
//             cv::cuda::resize(gpu_undistorted, gpu_resized, cv::Size(320, 320));

//             cv::Mat resized;
//             gpu_resized.download(resized);
//             std::vector<cv::Mat> img_batch = {resized};
//             cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);

//             infer(*context, stream, (void **)device_buffers, output_buffer_host, output_seg_buffer_host, 1,
//                   decode_ptr_host, decode_ptr_device, engine->getBindingDimensions(1).d[0], cuda_post_process);

//             std::vector<std::vector<Detection>> res_batch;
//             batch_nms(res_batch, output_buffer_host, 1, kOutputSize, kConfThresh, kNmsThresh);
//             auto &res = res_batch[0];

//             std::vector<Detection> lane_detections, drivable_detections;
//             for (const auto &det : res)
//             {
//                 std::cout << "[DEBUG] Detected class_id: " << det.class_id << ", confidence: " << det.conf << std::endl;
//                 if (det.class_id == 0)
//                     drivable_detections.push_back(det);
//                 if (det.class_id == 1)
//                     lane_detections.push_back(det);
//             }

//             cv::Mat lane_mask = generate_lane_mask_gpu(output_seg_buffer_host, kOutputSegSize, lane_detections);
//             cv::cuda::GpuMat gpu_lane_mask;
//             gpu_lane_mask.upload(lane_mask);
//             cv::cuda::GpuMat gpu_cleaned_lane = jetracer::vision::clean_lane_mask_cuda_full(gpu_lane_mask);
//             cv::Mat cleaned_lane_mask;
//             gpu_cleaned_lane.download(cleaned_lane_mask);

//             auto [pid_angle, overlay] = jetracer::pid::PIDexecute(cleaned_lane_mask, fps);
//             if (std::abs(pid_angle) < 0.5f)
//                 pid_angle = 0.0f;

//             bool danger = false;

//             // === EMERGENCY CHECK USING DRIVABLE MASK ===
//             cv::Mat drivable_mask;
//             bool obstacle_detected = false;
//             if (!drivable_detections.empty())
//             {
//                 auto drivable = process_mask(output_seg_buffer_host, kOutputSegSize, drivable_detections);
//                 drivable_mask = drivable[0];

//                 // Salvar drivable_mask para depuração
//                 cv::imwrite("outputs/debug/drivable_mask_" + std::to_string(frame_id) + ".png", drivable_mask * 255);

//                 // Restringir a análise à metade inferior da imagem
//                 cv::Mat lower_drivable = drivable_mask(cv::Range(drivable_mask.rows / 2, drivable_mask.rows), cv::Range::all());
//                 lower_drivable.convertTo(lower_drivable, CV_8UC1, 255.0);
//                 cv::threshold(lower_drivable, lower_drivable, 127, 255, cv::THRESH_BINARY);

//                 // Obter a metade inferior da máscara de faixa (cleaned_lane_mask)
//                 cv::Mat lower_lane = cleaned_lane_mask(cv::Range(cleaned_lane_mask.rows / 2, cleaned_lane_mask.rows), cv::Range::all());
//                 lower_lane.convertTo(lower_lane, CV_8UC1, 255.0);
//                 cv::threshold(lower_lane, lower_lane, 127, 255, cv::THRESH_BINARY);

//                 // Combinar as máscaras: apenas os pixels que são "drivable" E estão dentro da faixa
//                 cv::Mat masked_region;
//                 cv::bitwise_and(lower_drivable, lower_lane, masked_region);

//                 // Salvar masked_region para depuração
//                 cv::imwrite("outputs/debug/masked_region_" + std::to_string(frame_id) + ".png", masked_region * 255);

//                 // Contar pixels de obstáculo (não drivable) dentro da região da faixa para debug
//                 int obstacle_pixels = cv::countNonZero(255 - masked_region);
//                 std::cout << "[DEBUG] Obstacle pixels in danger zone (within lane): " << obstacle_pixels << std::endl;

//                 // Verificar se há detecções de obstáculos na área azul
//                 for (const auto &det : drivable_detections)
//                 {
//                     // Acessar as coordenadas do bbox como array [x1, y1, x2, y2]
//                     float x1 = det.bbox[0]; // Coordenada x do canto superior esquerdo
//                     float y1 = det.bbox[1]; // Coordenada y do canto superior esquerdo
//                     float x2 = det.bbox[2]; // Coordenada x do canto inferior direito
//                     float y2 = det.bbox[3]; // Coordenada y do canto inferior direito

//                     // Normalizar coordenadas para as dimensões de masked_region
//                     float scale_x = static_cast<float>(masked_region.cols) / 320.0f; // Supondo entrada 320x320
//                     float scale_y = static_cast<float>(masked_region.rows) / 160.0f; // Metade inferior de 320
//                     x1 *= scale_x;
//                     y1 *= scale_y;
//                     x2 *= scale_x;
//                     y2 *= scale_y;

//                     // Depuração das coordenadas
//                     std::cout << "[DEBUG] Detection bbox (normalized): x1=" << x1 << ", y1=" << y1 << ", x2=" << x2 << ", y2=" << y2 << std::endl;

//                     // Garantir que as coordenadas estejam dentro dos limites
//                     x1 = std::max(0.0f, std::min(x1, static_cast<float>(masked_region.cols - 1)));
//                     y1 = std::max(0.0f, std::min(y1, static_cast<float>(masked_region.rows - 1)));
//                     x2 = std::max(0.0f, std::min(x2, static_cast<float>(masked_region.cols - 1)));
//                     y2 = std::max(0.0f, std::min(y2, static_cast<float>(masked_region.rows - 1)));

//                     // Verificar se a detecção está na metade inferior da imagem
//                     if (y2 > masked_region.rows / 2)
//                     {
//                         // Definir o retângulo de detecção
//                         cv::Rect det_rect(cv::Point(x1, y1), cv::Point(x2, y2));
//                         // Interseção com a região válida da masked_region
//                         cv::Rect valid_roi(0, 0, masked_region.cols, masked_region.rows);
//                         cv::Rect intersected = det_rect & valid_roi;

//                         // Depuração da interseção
//                         std::cout << "[DEBUG] Intersected ROI: x=" << intersected.x << ", y=" << intersected.y
//                                   << ", width=" << intersected.width << ", height=" << intersected.height << std::endl;

//                         if (intersected.width > 0 && intersected.height > 0)
//                         {
//                             cv::Mat roi = masked_region(intersected);
//                             // Depuração da ROI
//                             int non_zero_pixels = cv::countNonZero(roi);
//                             int total_pixels = roi.total();
//                             int non_drivable_pixels = cv::countNonZero(roi == 0);
//                             std::cout << "[DEBUG] ROI non-zero: " << non_zero_pixels << ", Total: " << total_pixels
//                                       << ", Non-drivable: " << non_drivable_pixels << std::endl;

//                             // Verificar proporção de pixels não drivables
//                             float non_drivable_ratio = static_cast<float>(non_drivable_pixels) / total_pixels;
//                             if (!roi.empty() && non_drivable_ratio > 0.1f) // Pelo menos 10% da ROI deve ser não drivable
//                             {
//                                 obstacle_detected = true;
//                                 std::cout << "[DEBUG] Obstacle detected in ROI (ratio: " << non_drivable_ratio << ")" << std::endl;
//                                 break;
//                             }
//                         }
//                         else
//                         {
//                             std::cout << "[DEBUG] Invalid intersection, skipping detection" << std::endl;
//                         }
//                     }
//                 }

//                 // Visualizar zona drivable em azul semi-transparente
//                 cv::Mat visual = cv::Mat::zeros(drivable_mask.size(), CV_8UC3);
//                 cv::Mat lower_color = visual(cv::Range(drivable_mask.rows / 2, drivable_mask.rows), cv::Range::all());

//                 for (int y = 0; y < lower_color.rows; ++y)
//                 {
//                     for (int x = 0; x < lower_color.cols; ++x)
//                     {
//                         if (lower_drivable.at<uchar>(y, x) == 255)
//                             lower_color.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 150, 100); // azul
//                     }
//                 }

//                 // Combina com transparência
//                 cv::addWeighted(overlay, 0.6, visual, 0.7, 0.0, overlay);

//                 if (obstacle_detected)
//                 {
//                     danger = true;
//                     std::cout << "[!] Obstacle in drivable path (within lane). Reversing. Use negative speed!" << std::endl;
//                     emergency = true;
//                     last_clear_time = std::chrono::steady_clock::now();
//                 }
//             }
//             if (!danger)
//             {
//                 auto now = std::chrono::steady_clock::now();
//                 auto time_since_clear = std::chrono::duration_cast<std::chrono::seconds>(now - last_clear_time).count();
//                 if (emergency && time_since_clear >= resume_delay_sec)
//                 {
//                     std::cout << "[✓] Path cleared. Resuming." << std::endl;
//                     emergency = false;
//                 }
//                 if (!emergency)
//                 {
//                     try
//                     {
//                         std::cout << "Setting steering to center: " << static_cast<int>(pid_angle) << std::endl;
//                         jetracer.smooth_steering(static_cast<int>(pid_angle), 5);
//                     }
//                     catch (const std::exception &e)
//                     {
//                         std::cerr << "[ERROR] I2C failure: " << e.what() << std::endl;
//                         jetracer.stop();
//                         return 1;
//                     }
//                 }
//             }

//             fps_counter++;
//             auto now = std::chrono::steady_clock::now();
//             auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
//             if (elapsed >= 1)
//             {
//                 fps = fps_counter / (float)elapsed;
//                 start = now;
//                 fps_counter = 0;
//             }

//             writer.write(overlay);
//             frame_id++;
//             if (cv::waitKey(1) == 27)
//                 break;
//         }

//         jetracer.stop();
//         cap.release();
//         writer.release();
//         cv::destroyAllWindows();
//         cudaStreamDestroy(stream);
//         CUDA_CHECK(cudaFree(device_buffers[0]));
//         CUDA_CHECK(cudaFree(device_buffers[1]));
//         CUDA_CHECK(cudaFree(device_buffers[2]));
//         CUDA_CHECK(cudaFree(decode_ptr_device));
//         delete[] decode_ptr_host;
//         delete[] output_buffer_host;
//         delete[] output_seg_buffer_host;
//         delete context;
//         delete engine;
//         delete runtime;
//         cuda_preprocess_destroy();

//         std::cout << "Finished" << std::endl;
//         return 0;
//     }
//     catch (const std::exception &e)
//     {
//         std::cerr << "[ERROR] " << e.what() << std::endl;
//         if (jetracer_ptr)
//             jetracer_ptr->stop();
//         return 1;
//     }
// }
