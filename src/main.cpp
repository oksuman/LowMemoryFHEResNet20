#include <iostream>
#include <sys/stat.h>

#include "FHEController.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define GREEN_TEXT "\033[1;32m"
#define RED_TEXT "\033[1;31m"
#define RESET_COLOR "\033[0m"


struct LayerTiming {
    double initial_layer;
    double layer1;
    double layer2;
    double layer3;
    double final_layer;
    double total;
};

struct InferenceResult {
    LayerTiming timing;
    int predicted_class;
};

vector<double> read_image(const char *filename);

InferenceResult executeResNet20(const string& image_path);
InferenceResult executeResNet20_lazy(const string& image_path);

Ctxt initial_layer(const Ctxt& in);
Ctxt layer1(const Ctxt& in);
Ctxt layer2(const Ctxt& in);
Ctxt layer3(const Ctxt& in);
int final_layer(const Ctxt& in, Ctxt& out);

Ctxt initial_layer_lazy(const Ctxt& in);
Ctxt layer1_lazy(const Ctxt& in);
Ctxt layer2_lazy(const Ctxt& in);
Ctxt layer3_lazy(const Ctxt& in);
int final_layer_lazy(const Ctxt& in, Ctxt& out);

FHEController controller;

int verbose;
bool use_lazy;

/*
 * TODO:
 * 1) Migliorare convbn sfruttando tutti gli slot del ciphertext
 */

int main(int argc, char *argv[]) {
    // ========== CONFIGURATION ==========
    // Set parameter set to use (1, 2, 3, or 4)
    int experiment_id = 1;

    // Set experiment mode: false = baseline (hybrid), true = lazy (batched)
    // use_lazy = false;
    use_lazy = true;

    // Set verbosity level (0: minimal, 1: normal, 2: detailed)
    verbose = 2;

    // Define test images with ground truth labels
    // CIFAR-10: 0=Airplane, 1=Automobile, 2=Bird, 3=Cat, 4=Deer, 5=Dog, 6=Frog, 7=Horse, 8=Ship, 9=Truck
    struct TestImage {
        string path;
        int ground_truth;
        string description;
    };

    vector<TestImage> test_images = {
        {"../inputs/airplane.png", 0, "Airplane"},
        // {"../inputs/luis.png", 3, "Cat"},
        // {"../inputs/vale.jpg", 5, "Dog"}
    };

    int num_test_images = test_images.size();

    // ========== PARAMETER SET SELECTION ==========
    cout << "========================================" << endl;
    cout << "ResNet-20 FHE Inference Benchmark" << endl;
    cout << "========================================" << endl;
    cout << "Experiment ID: " << experiment_id << endl;
    cout << "Mode: " << (use_lazy ? "LAZY (Batched)" : "BASELINE (Hybrid)") << endl;
    cout << "Number of test images: " << num_test_images << endl;
    cout << "========================================" << endl;

    // Set parameter folder based on experiment ID and mode
    string mode_suffix = use_lazy ? "_lazy" : "_baseline";
    controller.parameters_folder = "keys_exp" + to_string(experiment_id) + mode_suffix;

    // Check if keys exist by checking for crypto-context.txt file
    struct stat sb;
    bool keys_exist = (stat(("../" + controller.parameters_folder + "/crypto-context.txt").c_str(), &sb) == 0);

    if (!keys_exist) {
        cout << "Keys not found. Generating keys for experiment " << experiment_id << "..." << endl;

        // Create directory
        mkdir(("../" + controller.parameters_folder).c_str(), 0777);

        // Set key switching technique based on mode
        controller.key_switch_technique = use_lazy ? BATCHED : HYBRID;

        // Generate context based on experiment ID
        switch (experiment_id) {
            case 1:
                controller.generate_context(16, 52, 48, 2, 3, 3, 59, true);
                break;
            case 2:
                controller.generate_context(16, 50, 46, 3, 4, 4, 200, true);
                break;
            case 3:
                controller.generate_context(16, 50, 46, 3, 5, 4, 119, true);
                break;
            case 4:
                controller.generate_context(16, 48, 44, 2, 4, 4, 59, true);
                break;
            default:
                cerr << "Invalid experiment ID: " << experiment_id << endl;
                exit(1);
        }

        cout << "Basic context built. Now generating bootstrapping and rotations keys..." << endl;
        cout << "Using " << (use_lazy ? "LAZY (Batched)" : "HYBRID") << " key switching" << endl;
        cout << "(This may take a while, depending on the machine)" << endl;

        if (use_lazy) {
            // Lazy mode: Use lazy key generation for 1/6 (layer1), standard for rest
            // NOTE: Only 1/6 uses lazy key generation for testing. Rest use standard generation.

            // 1/6: Lazy key generation
            controller.generate_bootstrapping_and_rotation_keys({1, -1, 32, -32, -1024},
                                                                     16384,
                                                                     true,
                                                                     "rotations-layer1.bin");
            cout << "1/6 done." << endl;
            controller.clear_context(16384);
            controller.load_context(false);

            // 2/6: Keys for downsample1024to256_lazy
            // First loop (lazy): 48 * k for k=1..15 → BatchedKS
            // Second loop (direct): uses standard rotation keys
            controller.generate_lazy_rotation_keys({
                1, 2, 4, 8,
                // First loop: 48 * k for k=1..15 (needed for BatchedKS)
                48, 96, 144, 192, 240, 288, 336, 384, 432, 480, 528, 576, 624, 672, 720,
                // Second loop: standard rotations (same as baseline)
                -(1024 - 256), (1024 - 256) * 32, -8192, -16384  // -768, 24576, -8192, -16384
            }, true, "rotations-layer2-downsample.bin");
            // controller.generate_rotation_keys({1, 2, 4, 8, 64-16, -(1024 - 256), (1024 - 256) * 32, -8192},
            //                                   true,
            //                                   "rotations-layer2-downsample.bin");
            cout << "2/6 done." << endl;
            controller.clear_context(0);
            controller.load_context(false);

            // 3/6: Temporarily using standard key generation
            // To enable lazy: 
            // controller.generate_bootstrapping_and_lazy_rotation_keys({1, -1, 16, -16, -256}, 8192, true, "rotations-layer2.bin");
            controller.generate_bootstrapping_and_rotation_keys({1, -1, 16, -16, -256},
                                              8192,
                                              true,
                                              "rotations-layer2.bin");
            cout << "3/6 done." << endl;
            controller.clear_context(8192);
            controller.load_context(false);

            // 4/6: Keys for downsample256to64_lazy
            // First loop (lazy): 24 * k for k=1..31 → BatchedKS
            // Second loop (direct): uses standard rotation keys
            controller.generate_lazy_rotation_keys({
                1, 2, 4,
                // First loop: 24 * k for k=1..31 (needed for BatchedKS)
                24, 48, 72, 96, 120, 144, 168, 192, 216, 240,
                264, 288, 312, 336, 360, 384, 408, 432, 456, 480,
                504, 528, 552, 576, 600, 624, 648, 672, 696, 720, 744,
                // Second loop: standard rotations (same as baseline)
                -(256 - 64), (256 - 64) * 64, -4096  // -192, 12288, -4096
            }, true, "rotations-layer3-downsample.bin");
            // controller.generate_rotation_keys({1, 2, 4, 32 - 8, -(256 - 64), (256 - 64) * 64, -4096},
            //                                   true,
            //                                   "rotations-layer3-downsample.bin");
            cout << "4/6 done." << endl;
            controller.clear_context(0);
            controller.load_context(false);

            // 5/6: Temporarily using standard key generation
            // To enable lazy: 
            // controller.generate_bootstrapping_and_lazy_rotation_keys({1, -1, 8, -8, -64}, 4096, true, "rotations-layer3.bin");
            controller.generate_bootstrapping_and_rotation_keys({1, -1, 8, -8, -64},
                                              4096,
                                              true,
                                              "rotations-layer3.bin");
            cout << "5/6 done." << endl;
            controller.clear_context(4096);
            controller.load_context(false);

            // 6/6: Temporarily using standard key generation
            // To enable lazy: 
            // controller.generate_lazy_rotation_keys({1, 2, 4, 8, 16, 32, -15, 64, 128, 256, 512, 1024, 2048}, true, "rotations-finallayer.bin");
            controller.generate_rotation_keys({1, 2, 4, 8, 16, 32, -15, 64, 128, 256, 512, 1024, 2048}, true, "rotations-finallayer.bin");
            cout << "6/6 done!" << endl;
        } else {
            // Baseline mode: Standard (HYBRID) key generation for all
            controller.generate_bootstrapping_and_rotation_keys({1, -1, 32, -32, -1024},
                                                                16384,
                                                                true,
                                                                "rotations-layer1.bin");
            cout << "1/6 done." << endl;
            controller.clear_context(16384);
            controller.load_context(false);
            controller.generate_rotation_keys({1, 2, 4, 8, 64-16, -(1024 - 256), (1024 - 256) * 32, -8192, -16384},
                                              true,
                                              "rotations-layer2-downsample.bin");
            cout << "2/6 done." << endl;
            controller.clear_context(0);
            controller.load_context(false);
            controller.generate_bootstrapping_and_rotation_keys({1, -1, 16, -16, -256},
                                              8192,
                                              true,
                                              "rotations-layer2.bin");
            cout << "3/6 done." << endl;
            controller.clear_context(8192);
            controller.load_context(false);
            controller.generate_rotation_keys({1, 2, 4, 32 - 8, -(256 - 64), (256 - 64) * 64, -4096},
                                              true,
                                              "rotations-layer3-downsample.bin");
            cout << "4/6 done." << endl;
            controller.clear_context(0);
            controller.load_context(false);
            controller.generate_bootstrapping_and_rotation_keys({1, -1, 8, -8, -64},
                                              4096,
                                              true,
                                              "rotations-layer3.bin");
            cout << "5/6 done." << endl;
            controller.clear_context(4096);
            controller.load_context(false);
            controller.generate_rotation_keys({1, 2, 4, 8, 16, 32, -15, 64, 128, 256, 512, 1024, 2048}, true, "rotations-finallayer.bin");
            cout << "6/6 done!" << endl;
        }

        controller.clear_context(0);
        controller.load_context(false);

        cout << "Context and keys created successfully." << endl;
    } else {
        cout << "Loading existing keys from " << controller.parameters_folder << "..." << endl;
        controller.load_context(verbose > 1);
    }

    cout << "Keys loaded. Ready to run inference." << endl;

    // ========== RUN INFERENCE ==========
    cout << "\n========================================" << endl;
    cout << "Running inference..." << endl;
    cout << "========================================" << endl;

    // Accumulate timing results and predictions
    LayerTiming total_timing = {0, 0, 0, 0, 0, 0};
    int correct_predictions = 0;

    for (int i = 0; i < num_test_images; i++) {
        cout << "\n--- Image " << (i+1) << "/" << num_test_images << " (" << test_images[i].description << ") ---" << endl;
        InferenceResult result = use_lazy ? executeResNet20_lazy(test_images[i].path) : executeResNet20(test_images[i].path);

        total_timing.initial_layer += result.timing.initial_layer;
        total_timing.layer1 += result.timing.layer1;
        total_timing.layer2 += result.timing.layer2;
        total_timing.layer3 += result.timing.layer3;
        total_timing.final_layer += result.timing.final_layer;
        total_timing.total += result.timing.total;

        // Check prediction
        bool is_correct = (result.predicted_class == test_images[i].ground_truth);
        if (is_correct) {
            correct_predictions++;
            cout << GREEN_TEXT << "✓ CORRECT" << RESET_COLOR << " - Predicted: " << utils::get_class(result.predicted_class) << endl;
        } else {
            cout << RED_TEXT << "✗ WRONG" << RESET_COLOR << " - Predicted: " << utils::get_class(result.predicted_class)
                 << ", Expected: " << test_images[i].description << endl;
        }
    }

    // Print average results
    cout << "\n========================================" << endl;
    cout << "BENCHMARK RESULTS" << endl;
    cout << "========================================" << endl;
    cout << "Experiment ID: " << experiment_id << endl;
    cout << "Number of images tested: " << num_test_images << endl;
    cout << "----------------------------------------" << endl;

    // Print accuracy
    double accuracy = (static_cast<double>(correct_predictions) / num_test_images) * 100.0;
    cout << "\nAccuracy: " << correct_predictions << "/" << num_test_images
         << " (" << fixed << setprecision(2) << accuracy << "%)" << endl;
    cout << "----------------------------------------" << endl;

    // Print timing
    if (num_test_images > 1) {
        cout << "\nAverage timing per layer:" << endl;
        print_average_seconds("  Initial layer", total_timing.initial_layer / num_test_images);
        print_average_seconds("  Layer 1", total_timing.layer1 / num_test_images);
        print_average_seconds("  Layer 2", total_timing.layer2 / num_test_images);
        print_average_seconds("  Layer 3", total_timing.layer3 / num_test_images);
        print_average_seconds("  Final layer", total_timing.final_layer / num_test_images);
        print_average_seconds("  Total", total_timing.total / num_test_images);
    } else {
        cout << "\nTiming per layer:" << endl;
        cout << "  Initial layer: " << fixed << setprecision(2) << total_timing.initial_layer << " sec" << endl;
        cout << "  Layer 1: " << fixed << setprecision(2) << total_timing.layer1 << " sec" << endl;
        cout << "  Layer 2: " << fixed << setprecision(2) << total_timing.layer2 << " sec" << endl;
        cout << "  Layer 3: " << fixed << setprecision(2) << total_timing.layer3 << " sec" << endl;
        cout << "  Final layer: " << fixed << setprecision(2) << total_timing.final_layer << " sec" << endl;
        cout << "  Total: " << fixed << setprecision(2) << total_timing.total << " sec" << endl;
    }
    cout << "========================================" << endl;

    return 0;
}

InferenceResult executeResNet20(const string& image_path) {
    InferenceResult result;
    LayerTiming& timing = result.timing;

    if (verbose >= 0) cout << "Encrypted ResNet20 classification started. (baseline)" << endl;

    Ctxt firstLayer, resLayer1, resLayer2, resLayer3, finalRes;

    bool print_intermediate_values = false;
    bool print_bootstrap_precision = false;

    if (verbose > 1) {
        print_intermediate_values = true;
        print_bootstrap_precision = true;
    }

    if (verbose >= 0) cout << "Classifying " << GREEN_TEXT << image_path << RESET_COLOR << "." << endl;

    vector<double> input_image = read_image(image_path.c_str());

    Ctxt in = controller.encrypt(input_image, controller.circuit_depth - 4 - get_relu_depth(controller.relu_degree));

    // Clear any existing keys before loading (important for multiple inferences)
    controller.clear_bootstrapping_and_rotation_keys(0);
    if (use_lazy) {
        controller.load_bootstrapping_and_lazy_rotation_keys("rotations-layer1.bin", 16384, verbose > 1);
    } else {
        controller.load_bootstrapping_and_rotation_keys("rotations-layer1.bin", 16384, verbose > 1);
    }

    if (print_bootstrap_precision){
        controller.bootstrap_precision(controller.encrypt(input_image, controller.circuit_depth - 2));
    }

    auto start_total = start_time();

    /*
     * Initial layer
     */
    auto start_initial = start_time();
    firstLayer = initial_layer(in);
    timing.initial_layer = get_duration_seconds(start_initial);
    if (print_intermediate_values) controller.print(firstLayer, 16384, "Initial layer: ");
    if (verbose >= 0) print_duration_seconds(start_initial, "Initial layer");

    /*
     * Layer 1: 16 channels of 32x32
     */
    auto start_layer1 = start_time();
    resLayer1 = layer1(firstLayer);
    timing.layer1 = get_duration_seconds(start_layer1);
    Serial::SerializeToFile("../checkpoints/layer1.bin", resLayer1, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer1, 16384, "Layer 1: ");
    if (verbose >= 0) print_duration_seconds(start_layer1, "Layer 1");

    /*
     * Layer 2: 32 channels of 16x16
     */
    auto start_layer2 = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer1.bin", resLayer1, SerType::BINARY);
    resLayer2 = layer2(resLayer1);
    timing.layer2 = get_duration_seconds(start_layer2);
    Serial::SerializeToFile("../checkpoints/layer2.bin", resLayer2, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer2, 8192, "Layer 2: ");
    if (verbose >= 0) print_duration_seconds(start_layer2, "Layer 2");

    /*
     * Layer 3: 64 channels of 8x8
     */
    auto start_layer3 = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer2.bin", resLayer2, SerType::BINARY);
    resLayer3 = layer3(resLayer2);
    timing.layer3 = get_duration_seconds(start_layer3);
    Serial::SerializeToFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer3, 4096, "Layer 3: ");
    if (verbose >= 0) print_duration_seconds(start_layer3, "Layer 3");

    /*
     * Final layer
     */
    auto start_final = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
    result.predicted_class = final_layer(resLayer3, finalRes);
    timing.final_layer = get_duration_seconds(start_final);
    Serial::SerializeToFile("../checkpoints/finalres.bin", finalRes, SerType::BINARY);
    if (verbose >= 0) print_duration_seconds(start_final, "Final layer");

    timing.total = get_duration_seconds(start_total);
    if (verbose >= 0) print_duration_seconds(start_total, "Total inference time");

    return result;
}

Ctxt initial_layer(const Ctxt& in) {
    double scale = 0.90;

    Ctxt res = controller.convbn_initial(in, scale, verbose > 1);
    res = controller.relu(res, scale, verbose > 1);

    return res;
}

int final_layer(const Ctxt& in, Ctxt& out) {
    controller.clear_bootstrapping_and_rotation_keys(4096);
    // Final layer always uses standard rotation keys (not lazy)
    controller.load_rotation_keys("rotations-finallayer.bin", false);

    controller.num_slots = 4096;

    Ptxt weight = controller.encode(read_fc_weight("../weights/fc.bin"), in->GetLevel(), controller.num_slots);

    Ctxt res = controller.rotsum(in, 64);
    res = controller.mult(res, controller.mask_mod(64, res->GetLevel(), 1.0 / 64.0));

    //From here, I need 10 repetitons, but I use 16 since *repeat* goes exponentially
    res = controller.repeat(res, 16);
    res = controller.mult(res, weight);
    res = controller.rotsum_padded(res, 64);

    if (verbose >= 0) {
        cout << "Decrypting the output..." << endl;
        controller.print(res, 10, "Output: ");
    }

    vector<double> clear_result = controller.decrypt_tovector(res, 10);

    //Index of the max element
    auto max_element_iterator = std::max_element(clear_result.begin(), clear_result.end());
    int index_max = distance(clear_result.begin(), max_element_iterator);

    if (verbose >= 0) {
        cout << "The input image is classified as " << YELLOW_TEXT << utils::get_class(index_max) << RESET_COLOR << "" << endl;
        cout << "The index of max element is " << YELLOW_TEXT << index_max << RESET_COLOR << "" << endl;
    }

    out = res;
    return index_max;
}

Ctxt layer3(const Ctxt& in) {
    double scaleSx = 0.63;
    double scaleDx = 0.40;

    bool timing = verbose > 1;

    if (verbose > 1) cout << "---Start: Layer3 - Block 1---" << endl;
    auto start = start_time();
    Ctxt boot_in = controller.bootstrap(in, timing);

    vector<Ctxt> res1sx = controller.convbn3264sx(boot_in, 7, 1, scaleSx, timing); //Questo è lento
    vector<Ctxt> res1dx = controller.convbn3264dx(boot_in, 7, 1, scaleDx, timing); //Questo è lento

    controller.clear_bootstrapping_and_rotation_keys(8192);
    if (use_lazy) {
        controller.load_lazy_rotation_keys("rotations-layer3-downsample.bin", timing);
    } else {
        controller.load_rotation_keys("rotations-layer3-downsample.bin", timing);
    }

    //N.B. questo downsampling usa un chain index in meno - posso accelerare convbn3264sx
    Ctxt fullpackSx = controller.downsample256to64(res1sx[0], res1sx[1]);
    Ctxt fullpackDx = controller.downsample256to64(res1dx[0], res1dx[1]);
    res1sx.clear();
    res1dx.clear();

    controller.clear_rotation_keys();
    if (use_lazy) {
        controller.load_bootstrapping_and_lazy_rotation_keys("rotations-layer3.bin", 4096, verbose > 1);
    } else {
        controller.load_bootstrapping_and_rotation_keys("rotations-layer3.bin", 4096, verbose > 1);
    }

    controller.num_slots = 4096;
    fullpackSx = controller.bootstrap(fullpackSx, timing);

    fullpackSx = controller.relu(fullpackSx, scaleSx, timing);
    fullpackSx = controller.convbn3(fullpackSx, 7, 2, scaleDx, timing);
    Ctxt res1 = controller.add(fullpackSx, fullpackDx);
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scaleDx, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 1---" << endl;

    double scale = 0.57;


    if (verbose > 1) cout << "---Start: Layer3 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    res2 = controller.convbn3(res1, 8, 1, scale, timing);
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.33;

    res2 = controller.convbn3(res2, 8, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(res1, scale));
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 2---" << endl;

    scale = 0.69;

    if (verbose > 1) cout << "---Start: Layer3 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;

    res3 = controller.convbn3(res2, 9, 1, scale, timing);
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.1;

    res3 = controller.convbn3(res3, 9, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(res2, scale));
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);
    res3 = controller.bootstrap(res3, timing);

    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 3---" << endl;


    return res3;
}

Ctxt layer2(const Ctxt& in) {

    double scaleSx = 0.57;
    double scaleDx = 0.40;


    bool timing = verbose > 1;

    if (verbose > 1) cout << "---Start: Layer2 - Block 1---" << endl;
    auto start = start_time();
    Ctxt boot_in = controller.bootstrap(in, timing);

    vector<Ctxt> res1sx = controller.convbn1632sx(boot_in, 4, 1, scaleSx, timing); //Questo è lento

    vector<Ctxt> res1dx = controller.convbn1632dx(boot_in, 4, 1, scaleDx, timing); //Questo è lento


    controller.clear_bootstrapping_and_rotation_keys(16384);
    if (use_lazy) {
        controller.load_lazy_rotation_keys("rotations-layer2-downsample.bin", timing);
    } else {
        controller.load_rotation_keys("rotations-layer2-downsample.bin", timing);
    }

    Ctxt fullpackSx = controller.downsample1024to256(res1sx[0], res1sx[1]);
    Ctxt fullpackDx = controller.downsample1024to256(res1dx[0], res1dx[1]);


    res1sx.clear();
    res1dx.clear();

    controller.clear_rotation_keys();
    if (use_lazy) {
        controller.load_bootstrapping_and_lazy_rotation_keys("rotations-layer2.bin", 8192, verbose > 1);
    } else {
        controller.load_bootstrapping_and_rotation_keys("rotations-layer2.bin", 8192, verbose > 1);
    }

    controller.num_slots = 8192;
    fullpackSx = controller.bootstrap(fullpackSx, timing);

    fullpackSx = controller.relu(fullpackSx, scaleSx, timing);

    //I use the scale of the right branch since they will be added together
    fullpackSx = controller.convbn2(fullpackSx, 4, 2, scaleDx, timing);
    Ctxt res1 = controller.add(fullpackSx, fullpackDx);
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scaleDx, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 1---" << endl;

    double scale = 0.76;

    if (verbose > 1) cout << "---Start: Layer2 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    res2 = controller.convbn2(res1, 5, 1, scale, timing);
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.37;

    res2 = controller.convbn2(res2, 5, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(res1, scale));
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 2---" << endl;

    scale = 0.63;

    if (verbose > 1) cout << "---Start: Layer2 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;
    res3 = controller.convbn2(res2, 6, 1, scale, timing);
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);
  
    scale = 0.25;

    res3 = controller.convbn2(res3, 6, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(res2, scale));
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 3---" << endl;

    return res3;
}

Ctxt layer1(const Ctxt& in) {
    bool timing = verbose > 1;
    double scale = 1.00;


    if (verbose > 1) cout << "---Start: Layer1 - Block 1---" << endl;
    auto start = start_time();
    Ctxt res1;
    res1 = controller.convbn(in, 1, 1, scale, timing);
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scale, timing);

    scale = 0.52;

    res1 = controller.convbn(res1, 1, 2, scale, timing);
    res1 = controller.add(res1, controller.mult(in, scale));
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 1---" << endl;

    scale = 0.55;


    if (verbose > 1) cout << "---Start: Layer1 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    res2 = controller.convbn(res1, 2, 1, scale, timing);
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.36;

    res2 = controller.convbn(res2, 2, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(res1, scale));
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 2---" << endl;
  
    scale = 0.63;

    if (verbose > 1) cout << "---Start: Layer1 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;
    res3 = controller.convbn(res2, 3, 1, scale, timing);
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.42;
  
    res3 = controller.convbn(res3, 3, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(res2, scale));
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 3---" << endl;

    return res3;
}

vector<double> read_image(const char *filename) {
    int width = 32;
    int height = 32;
    int channels = 3;
    unsigned char* image_data = stbi_load(filename, &width, &height, &channels, 0);

    if (!image_data) {
        cerr << "Could not load the image in " << filename << endl;
        return vector<double>();
    }

    vector<double> imageVector;
    imageVector.reserve(width * height * channels);

    for (int i = 0; i < width * height; ++i) {
        //Channel R
        imageVector.push_back(static_cast<double>(image_data[3 * i]) / 255.0f);
    }
    for (int i = 0; i < width * height; ++i) {
        //Channel G
        imageVector.push_back(static_cast<double>(image_data[1 + 3 * i]) / 255.0f);
    }
    for (int i = 0; i < width * height; ++i) {
        //Channel B
        imageVector.push_back(static_cast<double>(image_data[2 + 3 * i]) / 255.0f);
    }

    stbi_image_free(image_data);

    return imageVector;
}
/*
 * ==================================================
 * LAZY VERSIONS OF LAYER FUNCTIONS
 * ==================================================
 */

// Function declarations
Ctxt initial_layer_lazy(const Ctxt& in);
Ctxt layer1_lazy(const Ctxt& in);
Ctxt layer2_lazy(const Ctxt& in);
Ctxt layer3_lazy(const Ctxt& in);
int final_layer_lazy(const Ctxt& in, Ctxt& out);

Ctxt initial_layer_lazy(const Ctxt& in) {
    double scale = 0.90;
    Ctxt res = controller.convbn_initial_lazy(in, scale, verbose > 1);
    res = controller.relu_lazy(res, scale, verbose > 1);

    return res;
}

int final_layer_lazy(const Ctxt& in, Ctxt& out) {
    controller.clear_bootstrapping_and_rotation_keys(4096);
    controller.load_lazy_rotation_keys("rotations-finallayer.bin", false);

    controller.num_slots = 4096;

    Ptxt weight = controller.encode(read_fc_weight("../weights/fc.bin"), in->GetLevel(), controller.num_slots);

    Ctxt res = controller.rotsum_lazy(in, 64);
    res = controller.mult_lazy(res, controller.mask_mod(64, res->GetLevel(), 1.0 / 64.0));

    //From here, I need 10 repetitons, but I use 16 since *repeat* goes exponentially
    res = controller.repeat_lazy(res, 16);
    res = controller.mult_lazy(res, weight);
    res = controller.rotsum_padded_lazy(res, 64);

    if (verbose >= 0) {
        cout << "Decrypting the output..." << endl;
        controller.print(res, 10, "Output: ");
    }

    vector<double> clear_result = controller.decrypt_tovector(res, 10);

    //Index of the max element
    auto max_element_iterator = std::max_element(clear_result.begin(), clear_result.end());
    int index_max = distance(clear_result.begin(), max_element_iterator);

    if (verbose >= 0) {
        cout << "The input image is classified as " << YELLOW_TEXT << utils::get_class(index_max) << RESET_COLOR << "" << endl;
        cout << "The index of max element is " << YELLOW_TEXT << index_max << RESET_COLOR << "" << endl;
    }

    out = res;
    return index_max;
}

Ctxt layer1_lazy(const Ctxt& in) {
    bool timing = verbose > 1;
    double scale = 1.00;


    if (verbose > 1) cout << "---Start: Layer1 - Block 1---" << endl;
    auto start = start_time();
    Ctxt res1;
    res1 = controller.convbn(in, 1, 1, scale, timing);
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scale, timing);

    scale = 0.52;

    res1 = controller.convbn(res1, 1, 2, scale, timing);
    res1 = controller.add(res1, controller.mult(in, scale));
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 1---" << endl;

    scale = 0.55;


    if (verbose > 1) cout << "---Start: Layer1 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    res2 = controller.convbn(res1, 2, 1, scale, timing);
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.36;

    res2 = controller.convbn(res2, 2, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(res1, scale));
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 2---" << endl;
  
    scale = 0.63;

    if (verbose > 1) cout << "---Start: Layer1 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;
    res3 = controller.convbn(res2, 3, 1, scale, timing);
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.42;

    res3 = controller.convbn(res3, 3, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(res2, scale));
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 3---" << endl;

    return res3;
}

Ctxt layer2_lazy(const Ctxt& in) {

    double scaleSx = 0.57;
    double scaleDx = 0.40;


    bool timing = verbose > 1;

    if (verbose > 1) cout << "---Start: Layer2 - Block 1---" << endl;
    auto start = start_time();
    Ctxt boot_in = controller.bootstrap(in, timing);

    vector<Ctxt> res1sx = controller.convbn1632sx(boot_in, 4, 1, scaleSx, timing); //Questo è lento

    vector<Ctxt> res1dx = controller.convbn1632dx(boot_in, 4, 1, scaleDx, timing); //Questo è lento


    controller.clear_bootstrapping_and_rotation_keys(16384);
    // Load lazy keys only for downsampling
    controller.load_lazy_rotation_keys("rotations-layer2-downsample.bin", timing);

    if (verbose > 1) cout << "  Downsampling 1024->256..." << endl;
    auto downsample_start = start_time();
    Ctxt fullpackSx = controller.downsample1024to256_lazy(res1sx[0], res1sx[1]);
    Ctxt fullpackDx = controller.downsample1024to256_lazy(res1dx[0], res1dx[1]);
    if (verbose > 1) print_duration(downsample_start, "  Downsampling");


    res1sx.clear();
    res1dx.clear();

    controller.clear_rotation_keys();
    // Load regular keys for other operations
    controller.load_bootstrapping_and_rotation_keys("rotations-layer2.bin", 8192, verbose > 1);

    controller.num_slots = 8192;
    fullpackSx = controller.bootstrap(fullpackSx, timing);

    fullpackSx = controller.relu(fullpackSx, scaleSx, timing);

    //I use the scale of the right branch since they will be added together
    fullpackSx = controller.convbn2(fullpackSx, 4, 2, scaleDx, timing);
    Ctxt res1 = controller.add(fullpackSx, fullpackDx);
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scaleDx, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 1---" << endl;

    double scale = 0.76;

    if (verbose > 1) cout << "---Start: Layer2 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    res2 = controller.convbn2(res1, 5, 1, scale, timing);
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.37;

    res2 = controller.convbn2(res2, 5, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(res1, scale));
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 2---" << endl;

    scale = 0.63;

    if (verbose > 1) cout << "---Start: Layer2 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;
    res3 = controller.convbn2(res2, 6, 1, scale, timing);
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.25;

    res3 = controller.convbn2(res3, 6, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(res2, scale));
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 3---" << endl;

    return res3;
}

Ctxt layer3_lazy(const Ctxt& in) {
    double scaleSx = 0.63;
    double scaleDx = 0.40;

    bool timing = verbose > 1;

    if (verbose > 1) cout << "---Start: Layer3 - Block 1---" << endl;
    auto start = start_time();
    Ctxt boot_in = controller.bootstrap(in, timing);

    vector<Ctxt> res1sx = controller.convbn3264sx(boot_in, 7, 1, scaleSx, timing); //Questo è lento
    vector<Ctxt> res1dx = controller.convbn3264dx(boot_in, 7, 1, scaleDx, timing); //Questo è lento

    controller.clear_bootstrapping_and_rotation_keys(8192);
    // Load lazy keys only for downsampling
    controller.load_lazy_rotation_keys("rotations-layer3-downsample.bin", timing);

    if (verbose > 1) cout << "  Downsampling 256->64..." << endl;
    auto downsample_start = start_time();
    //N.B. questo downsampling usa un chain index in meno - posso accelerare convbn3264sx
    Ctxt fullpackSx = controller.downsample256to64_lazy(res1sx[0], res1sx[1]);
    Ctxt fullpackDx = controller.downsample256to64_lazy(res1dx[0], res1dx[1]);
    if (verbose > 1) print_duration(downsample_start, "  Downsampling");
    res1sx.clear();
    res1dx.clear();

    controller.clear_rotation_keys();
    // Load regular keys for other operations
    controller.load_bootstrapping_and_rotation_keys("rotations-layer3.bin", 4096, verbose > 1);

    controller.num_slots = 4096;
    fullpackSx = controller.bootstrap(fullpackSx, timing);

    fullpackSx = controller.relu(fullpackSx, scaleSx, timing);
    fullpackSx = controller.convbn3(fullpackSx, 7, 2, scaleDx, timing);
    Ctxt res1 = controller.add(fullpackSx, fullpackDx);
    res1 = controller.bootstrap(res1, timing);
    res1 = controller.relu(res1, scaleDx, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 1---" << endl;

    double scale = 0.57;


    if (verbose > 1) cout << "---Start: Layer3 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    res2 = controller.convbn3(res1, 8, 1, scale, timing);
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.33;

    res2 = controller.convbn3(res2, 8, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(res1, scale));
    res2 = controller.bootstrap(res2, timing);
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 2---" << endl;

    scale = 0.69;

    if (verbose > 1) cout << "---Start: Layer3 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;

    res3 = controller.convbn3(res2, 9, 1, scale, timing);
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.1;

    res3 = controller.convbn3(res3, 9, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(res2, scale));
    res3 = controller.bootstrap(res3, timing);
    res3 = controller.relu(res3, scale, timing);
    res3 = controller.bootstrap(res3, timing);

    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 3---" << endl;


    return res3;
}


// Lazy version of executeResNet20
InferenceResult executeResNet20_lazy(const string& image_path);

InferenceResult executeResNet20_lazy(const string& image_path) {
    InferenceResult result;
    LayerTiming& timing = result.timing;

    if (verbose >= 0) cout << "Encrypted ResNet20 classification started. (lazy)" << endl;

    Ctxt firstLayer, resLayer1, resLayer2, resLayer3, finalRes;

    bool print_intermediate_values = false;
    bool print_bootstrap_precision = false;

    if (verbose > 1) {
        print_intermediate_values = true;
    }

    if (verbose >= 0) cout << "Classifying " << GREEN_TEXT << image_path << RESET_COLOR << "." << endl;

    vector<double> input_image = read_image(image_path.c_str());

    Ctxt in = controller.encrypt(input_image, controller.circuit_depth - 4 - get_relu_depth(controller.relu_degree));

    // Clear any existing keys before loading (important for multiple inferences)
    controller.clear_bootstrapping_and_rotation_keys(0);
    if (use_lazy) {
        // controller.load_bootstrapping_and_lazy_rotation_keys("rotations-layer1.bin", 16384, verbose > 1);
        controller.load_bootstrapping_and_rotation_keys("rotations-layer1.bin", 16384, verbose > 1);
    } else {
        controller.load_bootstrapping_and_rotation_keys("rotations-layer1.bin", 16384, verbose > 1);
    }

    if (print_bootstrap_precision){
        controller.bootstrap_precision(controller.encrypt(input_image, controller.circuit_depth - 2));
    }

    auto start_total = start_time();

    /*
     * Initial layer
     */
    auto start_initial = start_time();
    // firstLayer = initial_layer_lazy(in);
    firstLayer = initial_layer(in);
    timing.initial_layer = get_duration_seconds(start_initial);
    if (print_intermediate_values) controller.print(firstLayer, 16384, "Initial layer: ");
    if (verbose >= 0) print_duration_seconds(start_initial, "Initial layer");

    /*
     * Layer 1: 16 channels of 32x32
     */
    auto start_layer1 = start_time();
    // resLayer1 = layer1_lazy(firstLayer);
    resLayer1 = layer1(firstLayer);
    timing.layer1 = get_duration_seconds(start_layer1);
    Serial::SerializeToFile("../checkpoints/layer1.bin", resLayer1, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer1, 16384, "Layer 1: ");
    if (verbose >= 0) print_duration_seconds(start_layer1, "Layer 1");

    /*
     * Layer 2: 32 channels of 16x16
     */
    auto start_layer2 = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer1.bin", resLayer1, SerType::BINARY);
    resLayer2 = layer2_lazy(resLayer1);
    timing.layer2 = get_duration_seconds(start_layer2);
    Serial::SerializeToFile("../checkpoints/layer2.bin", resLayer2, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer2, 8192, "Layer 2: ");
    if (verbose >= 0) print_duration_seconds(start_layer2, "Layer 2");

    /*
     * Layer 3: 64 channels of 8x8
     */
    auto start_layer3 = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer2.bin", resLayer2, SerType::BINARY);
    resLayer3 = layer3_lazy(resLayer2);
    timing.layer3 = get_duration_seconds(start_layer3);
    Serial::SerializeToFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer3, 4096, "Layer 3: ");
    if (verbose >= 0) print_duration_seconds(start_layer3, "Layer 3");

    /*
     * Final layer
     */
    auto start_final = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
    result.predicted_class = final_layer(resLayer3, finalRes);
    timing.final_layer = get_duration_seconds(start_final);
    Serial::SerializeToFile("../checkpoints/finalres.bin", finalRes, SerType::BINARY);
    if (verbose >= 0) print_duration_seconds(start_final, "Final layer");

    timing.total = get_duration_seconds(start_total);
    if (verbose >= 0) print_duration_seconds(start_total, "Total inference time");

    return result;
}
