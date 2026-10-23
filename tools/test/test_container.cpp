#include <cassert>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"
#include "allocation_tracking.h"

#include "NAM/container.h"
#include "NAM/get_dsp.h"
#include "NAM/slimmable.h"

namespace test_container
{

class CountingDSP : public nam::DSP
{
public:
  explicit CountingDSP(NAM_SAMPLE process_value)
  : DSP(1, 1, 48000.0)
  , process_value(process_value)
  {
  }

  void Reset(const double sampleRate, const int maxBufferSize) override
  {
    if (on_reset)
      on_reset();

    reset_count++;
    reset_sample_rate = sampleRate;
    reset_buffer_size = maxBufferSize;
    DSP::Reset(sampleRate, maxBufferSize);
  }

  void prewarm() override { prewarm_count++; }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    (void)input;
    process_count++;
    for (int i = 0; i < num_frames; i++)
      output[0][i] = process_value;
  }

  const NAM_SAMPLE process_value;
  int reset_count = 0;
  int prewarm_count = 0;
  int process_count = 0;
  double reset_sample_rate = 0.0;
  int reset_buffer_size = 0;
  std::function<void()> on_reset;
};

std::unique_ptr<nam::container::ContainerModel> build_counting_container(CountingDSP*& small, CountingDSP*& large)
{
  auto small_model = std::make_unique<CountingDSP>((NAM_SAMPLE)1.0);
  auto large_model = std::make_unique<CountingDSP>((NAM_SAMPLE)2.0);

  small = small_model.get();
  large = large_model.get();

  std::vector<nam::container::Submodel> submodels;
  submodels.push_back({0.5, std::move(small_model)});
  submodels.push_back({1.0, std::move(large_model)});

  return std::make_unique<nam::container::ContainerModel>(std::move(submodels), 48000.0);
}

NAM_SAMPLE process_one_sample(nam::DSP* dsp)
{
  NAM_SAMPLE input = (NAM_SAMPLE)0.0;
  NAM_SAMPLE output = (NAM_SAMPLE)-1.0;
  NAM_SAMPLE* in_ptr = &input;
  NAM_SAMPLE* out_ptr = &output;
  dsp->process(&in_ptr, &out_ptr, 1);
  return output;
}

// Helper: load a .nam file as JSON
nlohmann::json load_nam_json(const std::string& path)
{
  std::ifstream f(path);
  if (!f.is_open())
    throw std::runtime_error("Cannot open " + path);
  nlohmann::json j;
  f >> j;
  return j;
}

// Build a SlimmableContainer JSON from 3 .nam files
nlohmann::json build_container_json(const std::string& small_path, const std::string& medium_path,
                                    const std::string& large_path)
{
  nlohmann::json small_model = load_nam_json(small_path);
  nlohmann::json medium_model = load_nam_json(medium_path);
  nlohmann::json large_model = load_nam_json(large_path);

  nlohmann::json container;
  container["version"] = "0.7.0";
  container["architecture"] = "SlimmableContainer";
  container["config"]["submodels"] = nlohmann::json::array({{{"max_value", 0.33}, {"model", small_model}},
                                                            {{"max_value", 0.66}, {"model", medium_model}},
                                                            {{"max_value", 1.0}, {"model", large_model}}});
  container["weights"] = nlohmann::json::array();
  container["sample_rate"] = 48000;
  return container;
}

// Helper to process audio through a DSP model and verify finite output
void process_and_verify(nam::DSP* dsp, int num_buffers, int buffer_size)
{
  const double sample_rate = dsp->GetExpectedSampleRate() > 0 ? dsp->GetExpectedSampleRate() : 48000.0;
  dsp->Reset(sample_rate, buffer_size);

  std::vector<NAM_SAMPLE> input(buffer_size);
  std::vector<NAM_SAMPLE> output(buffer_size);
  NAM_SAMPLE* in_ptr = input.data();
  NAM_SAMPLE* out_ptr = output.data();

  for (int buf = 0; buf < num_buffers; buf++)
  {
    for (int i = 0; i < buffer_size; i++)
      input[i] = (NAM_SAMPLE)(0.1 * ((buf * buffer_size + i) % 100) / 100.0);

    dsp->process(&in_ptr, &out_ptr, buffer_size);

    for (int i = 0; i < buffer_size; i++)
      assert(std::isfinite(output[i]));
  }
}

// =====================================================================
// Tests
// =====================================================================

void test_container_loads_from_json()
{
  auto j =
    build_container_json("example_models/lstm.nam", "example_models/wavenet.nam", "example_models/wavenet_a2_max.nam");
  auto dsp = nam::get_dsp(j);
  assert(dsp != nullptr);
}

void test_container_processes_audio()
{
  auto j =
    build_container_json("example_models/lstm.nam", "example_models/wavenet.nam", "example_models/wavenet_a2_max.nam");
  auto dsp = nam::get_dsp(j);
  process_and_verify(dsp.get(), 3, 64);
}

void test_container_slimmable_selects_submodel()
{
  auto j =
    build_container_json("example_models/lstm.nam", "example_models/wavenet.nam", "example_models/wavenet_a2_max.nam");
  auto dsp = nam::get_dsp(j);
  const double sample_rate = 48000.0;
  const int buffer_size = 64;
  dsp->Reset(sample_rate, buffer_size);

  std::vector<NAM_SAMPLE> input(buffer_size, 0.1);
  std::vector<NAM_SAMPLE> out_small(buffer_size);
  std::vector<NAM_SAMPLE> out_large(buffer_size);
  NAM_SAMPLE* in_ptr = input.data();
  NAM_SAMPLE* out_ptr;

  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(dsp.get());
  assert(slimmable != nullptr);
  auto runtime = dsp->GetRuntimeDSPInfo();
  assert(runtime.is_container);
  assert(runtime.active_submodel_index == 2);

  // Process at minimum size (selects first submodel)
  slimmable->SetSlimmableSize(0.0);
  runtime = dsp->GetRuntimeDSPInfo();
  assert(runtime.is_container);
  assert(runtime.active_submodel_index == 0);
  out_ptr = out_small.data();
  dsp->process(&in_ptr, &out_ptr, buffer_size);

  // Process at maximum size (selects last submodel)
  slimmable->SetSlimmableSize(1.0);
  runtime = dsp->GetRuntimeDSPInfo();
  assert(runtime.is_container);
  assert(runtime.active_submodel_index == 2);
  out_ptr = out_large.data();
  dsp->process(&in_ptr, &out_ptr, buffer_size);

  // The outputs should differ since different models are active
  // (Not guaranteed for every sample, but statistically they should differ)
  bool any_different = false;
  for (int i = 0; i < buffer_size; i++)
  {
    if (std::abs(out_small[i] - out_large[i]) > 1e-6)
    {
      any_different = true;
      break;
    }
  }
  assert(any_different);
}

void test_container_boundary_values()
{
  auto j =
    build_container_json("example_models/lstm.nam", "example_models/wavenet.nam", "example_models/wavenet_a2_max.nam");
  auto dsp = nam::get_dsp(j);
  const double sample_rate = 48000.0;
  const int buffer_size = 16;
  dsp->Reset(sample_rate, buffer_size);

  std::vector<NAM_SAMPLE> input(buffer_size, 0.05);
  std::vector<NAM_SAMPLE> output(buffer_size);
  NAM_SAMPLE* in_ptr = input.data();
  NAM_SAMPLE* out_ptr = output.data();

  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(dsp.get());
  assert(slimmable != nullptr);

  // Test exact boundary values (max_value is exclusive: val < max_value selects that submodel)
  slimmable->SetSlimmableSize(0.32); // Should select first submodel (0.32 < 0.33)
  dsp->process(&in_ptr, &out_ptr, buffer_size);
  for (int i = 0; i < buffer_size; i++)
    assert(std::isfinite(output[i]));

  slimmable->SetSlimmableSize(0.33); // Should select second submodel (0.33 is NOT < 0.33, but IS < 0.66)
  dsp->process(&in_ptr, &out_ptr, buffer_size);
  for (int i = 0; i < buffer_size; i++)
    assert(std::isfinite(output[i]));

  slimmable->SetSlimmableSize(0.65); // Should select second submodel (0.65 < 0.66)
  dsp->process(&in_ptr, &out_ptr, buffer_size);
  for (int i = 0; i < buffer_size; i++)
    assert(std::isfinite(output[i]));

  slimmable->SetSlimmableSize(0.66); // Should select third/last submodel (0.66 is NOT < 0.66, fallback)
  dsp->process(&in_ptr, &out_ptr, buffer_size);
  for (int i = 0; i < buffer_size; i++)
    assert(std::isfinite(output[i]));

  slimmable->SetSlimmableSize(1.0); // Should select third/last submodel (fallback)
  dsp->process(&in_ptr, &out_ptr, buffer_size);
  for (int i = 0; i < buffer_size; i++)
    assert(std::isfinite(output[i]));
}

void test_container_empty_submodels_throws()
{
  nlohmann::json j;
  j["version"] = "0.7.0";
  j["architecture"] = "SlimmableContainer";
  j["config"]["submodels"] = nlohmann::json::array();
  j["weights"] = nlohmann::json::array();
  j["sample_rate"] = 48000;

  bool threw = false;
  try
  {
    auto dsp = nam::get_dsp(j);
  }
  catch (const std::runtime_error&)
  {
    threw = true;
  }
  assert(threw);
}

void test_container_last_max_value_must_cover_one()
{
  // Build a container where last max_value < 1.0
  auto small_json = load_nam_json("example_models/lstm.nam");

  nlohmann::json j;
  j["version"] = "0.7.0";
  j["architecture"] = "SlimmableContainer";
  j["config"]["submodels"] = nlohmann::json::array({{{"max_value", 0.5}, {"model", small_json}}});
  j["weights"] = nlohmann::json::array();
  j["sample_rate"] = 48000;

  // Suppress the version warning
  std::streambuf* originalCerr = std::cerr.rdbuf();
  std::ostringstream nullStream;
  std::cerr.rdbuf(nullStream.rdbuf());

  bool threw = false;
  try
  {
    auto dsp = nam::get_dsp(j);
  }
  catch (const std::runtime_error&)
  {
    threw = true;
  }
  assert(threw);

  std::cerr.rdbuf(originalCerr);
}

void test_container_unsorted_submodels_throws()
{
  auto small_json = load_nam_json("example_models/lstm.nam");
  auto medium_json = load_nam_json("example_models/wavenet.nam");

  nlohmann::json j;
  j["version"] = "0.7.0";
  j["architecture"] = "SlimmableContainer";
  j["config"]["submodels"] =
    nlohmann::json::array({{{"max_value", 0.8}, {"model", small_json}}, {{"max_value", 0.5}, {"model", medium_json}}});
  j["weights"] = nlohmann::json::array();
  j["sample_rate"] = 48000;

  std::streambuf* originalCerr = std::cerr.rdbuf();
  std::ostringstream nullStream;
  std::cerr.rdbuf(nullStream.rdbuf());

  bool threw = false;
  try
  {
    auto dsp = nam::get_dsp(j);
  }
  catch (const std::runtime_error&)
  {
    threw = true;
  }
  assert(threw);

  std::cerr.rdbuf(originalCerr);
}

void test_container_sample_rate_mismatch_throws()
{
  // Create two models with different sample rates
  auto model_48k = load_nam_json("example_models/lstm.nam");
  auto model_44k = load_nam_json("example_models/lstm.nam");
  model_44k["sample_rate"] = 44100;

  nlohmann::json j;
  j["version"] = "0.7.0";
  j["architecture"] = "SlimmableContainer";
  j["config"]["submodels"] =
    nlohmann::json::array({{{"max_value", 0.5}, {"model", model_44k}}, {{"max_value", 1.0}, {"model", model_48k}}});
  j["weights"] = nlohmann::json::array();
  j["sample_rate"] = 48000;

  std::streambuf* originalCerr = std::cerr.rdbuf();
  std::ostringstream nullStream;
  std::cerr.rdbuf(nullStream.rdbuf());

  bool threw = false;
  try
  {
    auto dsp = nam::get_dsp(j);
  }
  catch (const std::runtime_error&)
  {
    threw = true;
  }
  assert(threw);

  std::cerr.rdbuf(originalCerr);
}

void test_container_load_from_file()
{
  std::filesystem::path path("example_models/slimmable_container.nam");
  auto dsp = nam::get_dsp(path);
  assert(dsp != nullptr);
  process_and_verify(dsp.get(), 3, 64);
}

void test_container_default_is_max_size()
{
  auto j =
    build_container_json("example_models/lstm.nam", "example_models/wavenet.nam", "example_models/wavenet_a2_max.nam");
  auto dsp = nam::get_dsp(j);
  const double sample_rate = 48000.0;
  const int buffer_size = 64;
  dsp->Reset(sample_rate, buffer_size);

  std::vector<NAM_SAMPLE> input(buffer_size, 0.1);
  std::vector<NAM_SAMPLE> out_default(buffer_size);
  std::vector<NAM_SAMPLE> out_max(buffer_size);
  NAM_SAMPLE* in_ptr = input.data();
  NAM_SAMPLE* out_ptr;

  // Ensure both predictions start from identical model state.
  dsp->ResetAndPrewarm(sample_rate, buffer_size);
  // Process with default (should be max size)
  out_ptr = out_default.data();
  dsp->process(&in_ptr, &out_ptr, buffer_size);

  // Explicitly set to max
  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(dsp.get());
  assert(slimmable != nullptr);
  slimmable->SetSlimmableSize(1.0);
  dsp->ResetAndPrewarm(sample_rate, buffer_size);
  out_ptr = out_max.data();
  dsp->process(&in_ptr, &out_ptr, buffer_size);

  // Both should produce the same output (same model active)
  for (int i = 0; i < buffer_size; i++)
    assert(std::abs(out_default[i] - out_max[i]) < 1e-6);
}

void test_container_reset_only_resets_active_submodel()
{
  CountingDSP* small = nullptr;
  CountingDSP* large = nullptr;
  auto dsp = build_counting_container(small, large);

  dsp->Reset(44100.0, 128);

  assert(small->reset_count == 0);
  assert(small->prewarm_count == 0);

  assert(large->reset_count == 1);
  assert(large->prewarm_count == 0);
  assert(large->reset_sample_rate == 44100.0);
  assert(large->reset_buffer_size == 128);
}

void test_container_reset_and_prewarm_only_warms_active_submodel()
{
  CountingDSP* small = nullptr;
  CountingDSP* large = nullptr;
  auto dsp = build_counting_container(small, large);

  dsp->ResetAndPrewarm(44100.0, 128);

  assert(small->reset_count == 0);
  assert(small->prewarm_count == 0);
  assert(large->reset_count == 1);
  assert(large->prewarm_count == 1);
}

void test_container_exposes_active_submodel_metadata()
{
  CountingDSP* small = nullptr;
  CountingDSP* large = nullptr;
  auto dsp = build_counting_container(small, large);

  small->SetInputLevel(18.3);
  small->SetOutputLevel(12.3);
  small->SetLoudness(-37.84);
  large->SetInputLevel(8.25);
  large->SetOutputLevel(4.0);
  large->SetLoudness(-25.5);

  // Containers default to their largest child.
  assert(dsp->HasInputLevel());
  assert(dsp->HasOutputLevel());
  assert(dsp->HasLoudness());
  assert(std::abs(dsp->GetInputLevel() - 8.25) < 1e-6);
  assert(std::abs(dsp->GetOutputLevel() - 4.0) < 1e-6);
  assert(std::abs(dsp->GetLoudness() - -25.5) < 1e-6);

  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(dsp.get());
  assert(slimmable != nullptr);
  slimmable->SetSlimmableSize(0.0);

  assert(std::abs(dsp->GetInputLevel() - 18.3) < 1e-6);
  assert(std::abs(dsp->GetOutputLevel() - 12.3) < 1e-6);
  assert(std::abs(dsp->GetLoudness() - -37.84) < 1e-6);
}

void test_container_reports_missing_active_submodel_metadata()
{
  CountingDSP* small = nullptr;
  CountingDSP* large = nullptr;
  auto dsp = build_counting_container(small, large);

  large->SetInputLevel(8.25);
  large->SetOutputLevel(4.0);
  large->SetLoudness(-25.5);
  assert(dsp->HasInputLevel());
  assert(dsp->HasOutputLevel());
  assert(dsp->HasLoudness());

  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(dsp.get());
  assert(slimmable != nullptr);
  slimmable->SetSlimmableSize(0.0);

  assert(!dsp->HasInputLevel());
  assert(!dsp->HasOutputLevel());
  assert(!dsp->HasLoudness());
}

void test_container_reset_clears_cached_wavenet_history()
{
  const std::filesystem::path path("example_models/slimmable_container.nam");
  auto cached = nam::get_dsp(path);
  auto fresh = nam::get_dsp(path);
  const double sample_rate = 48000.0;
  const int buffer_size = 64;

  cached->Reset(sample_rate, buffer_size);
  fresh->Reset(sample_rate, buffer_size);

  std::vector<NAM_SAMPLE> dirty_input(buffer_size, (NAM_SAMPLE)0.75);
  std::vector<NAM_SAMPLE> dirty_output(buffer_size);
  NAM_SAMPLE* dirty_input_ptr = dirty_input.data();
  NAM_SAMPLE* dirty_output_ptr = dirty_output.data();
  for (int block = 0; block < 8; block++)
    cached->process(&dirty_input_ptr, &dirty_output_ptr, buffer_size);

  // This is the cached-model path used by Guitarix. It must clear the active
  // WaveNet's convolution history without requiring a prewarm pass.
  cached->Reset(sample_rate, buffer_size);

  std::vector<NAM_SAMPLE> probe_input(buffer_size, (NAM_SAMPLE)0.1);
  std::vector<NAM_SAMPLE> cached_output(buffer_size);
  std::vector<NAM_SAMPLE> fresh_output(buffer_size);
  NAM_SAMPLE* probe_input_ptr = probe_input.data();
  NAM_SAMPLE* cached_output_ptr = cached_output.data();
  NAM_SAMPLE* fresh_output_ptr = fresh_output.data();
  cached->process(&probe_input_ptr, &cached_output_ptr, buffer_size);
  fresh->process(&probe_input_ptr, &fresh_output_ptr, buffer_size);

  for (int i = 0; i < buffer_size; i++)
    assert(std::abs(cached_output[i] - fresh_output[i]) < 1e-6);
}

void test_container_switch_resets_before_activation()
{
  CountingDSP* small = nullptr;
  CountingDSP* large = nullptr;
  auto dsp = build_counting_container(small, large);
  dsp->Reset(48000.0, 64);

  NAM_SAMPLE value_during_reset = (NAM_SAMPLE)-1.0;
  small->on_reset = [&]() { value_during_reset = process_one_sample(dsp.get()); };

  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(dsp.get());
  assert(slimmable != nullptr);
  slimmable->SetSlimmableSize(0.0);

  assert(small->reset_count == 1);
  assert(value_during_reset == large->process_value);
  assert(process_one_sample(dsp.get()) == small->process_value);
}

int selected_model_constructions = 0;

class SelectedCountingConfig : public nam::ModelConfig
{
public:
  double value;
  explicit SelectedCountingConfig(double value) : value(value) {}
  std::unique_ptr<nam::DSP> create(std::vector<float>, double) override
  {
    ++selected_model_constructions;
    return std::make_unique<CountingDSP>((NAM_SAMPLE)value);
  }
};

void test_container_selected_only_constructs_one_child()
{
  auto& registry = nam::ConfigParserRegistry::instance();
  if (!registry.has("SelectedCountingTest"))
    registry.registerParser("SelectedCountingTest", [](const nlohmann::json& config, double) {
      return std::make_unique<SelectedCountingConfig>(config.at("value").get<double>());
    });

  auto child = [](double value) {
    return nlohmann::json{{"version", "0.7.0"}, {"architecture", "SelectedCountingTest"},
                          {"config", {{"value", value}}}, {"weights", nlohmann::json::array()},
                          {"sample_rate", 48000}, {"metadata", {{"input_level_dbu", value + 10.0}}}};
  };
  nlohmann::json config = {{"version", "0.7.0"}, {"architecture", "SlimmableContainer"},
    {"config", {{"submodels", nlohmann::json::array({
      {{"max_value", 0.5}, {"model", child(1.0)}},
      {{"max_value", 1.0}, {"model", child(2.0)}}})}}},
    {"weights", nlohmann::json::array()}, {"sample_rate", 48000}};

  selected_model_constructions = 0;
  auto small = nam::get_dsp(config, nam::PrewarmMode::SKIP, 0.49);
  assert(selected_model_constructions == 1);
  assert(small->GetRuntimeDSPInfo().active_submodel_index == 0);
  assert(small->GetInputLevel() == 11.0);
  assert(process_one_sample(small.get()) == (NAM_SAMPLE)1.0);
  auto* slimmable = dynamic_cast<nam::SlimmableModel*>(small.get());
  slimmable->SetSlimmableSize(0.1); // Same selected child remains valid.
  bool threw = false;
  try { slimmable->SetSlimmableSize(0.5); }
  catch (const std::runtime_error&) { threw = true; }
  assert(threw && selected_model_constructions == 1);
  assert(process_one_sample(small.get()) == (NAM_SAMPLE)1.0);

  auto large = nam::get_dsp(config, nam::PrewarmMode::SKIP, 0.5);
  assert(selected_model_constructions == 2);
  assert(large->GetRuntimeDSPInfo().active_submodel_index == 1);
  assert(large->GetInputLevel() == 12.0);
  config["metadata"]["input_level_dbu"] = 20.0;
  auto overridden = nam::get_dsp(config, nam::PrewarmMode::SKIP, 0.0);
  assert(overridden->GetInputLevel() == 20.0);

  // The original API keeps dynamically switchable containers for other hosts.
  selected_model_constructions = 0;
  auto dynamic = nam::get_dsp(config, nam::PrewarmMode::SKIP);
  assert(selected_model_constructions == 2);
  dynamic_cast<nam::SlimmableModel*>(dynamic.get())->SetSlimmableSize(0.0);
  assert(process_one_sample(dynamic.get()) == (NAM_SAMPLE)1.0);
  dynamic_cast<nam::SlimmableModel*>(dynamic.get())->SetSlimmableSize(1.0);
  assert(process_one_sample(dynamic.get()) == (NAM_SAMPLE)2.0);
}

void test_container_bounded_host_processing_matches_large_graph()
{
  constexpr int model_block_frames = 256;
  const std::filesystem::path path("example_models/slimmable_container.nam");
  for (const double size : {0.0, 1.0})
  {
    auto large = nam::get_dsp(path, nam::PrewarmMode::SKIP, size);
    auto bounded = nam::get_dsp(path, nam::PrewarmMode::SKIP, size);
    large->Reset(48000.0, 32769);
    bounded->Reset(48000.0, model_block_frames);
    // Include JACK-sized, exact-boundary, odd, and resampled-size callbacks.
    for (const int count : {1, 32, 256, 257, 8192, 32769, 17})
    {
      std::vector<NAM_SAMPLE> input(count), expected(count), actual(count + 2, (NAM_SAMPLE)123.0);
      for (int i = 0; i < count; ++i) input[i] = (NAM_SAMPLE)(0.1 * std::sin(i * 0.37));
      NAM_SAMPLE* in = input.data();
      NAM_SAMPLE* out = expected.data();
      // Compare allocation behavior with the unchunked graph as well as
      // samples. Some existing architectures (e.g. LSTM hidden-state copies)
      // allocate internally; bounded processing must not add any allocations.
      allocation_tracking::g_allocation_count = 0;
      allocation_tracking::g_deallocation_count = 0;
      allocation_tracking::g_tracking_enabled = true;
      large->process(&in, &out, count);
      allocation_tracking::g_tracking_enabled = false;
      const int allocations = allocation_tracking::g_allocation_count;
      const int deallocations = allocation_tracking::g_deallocation_count;
      const std::string allocation_test_name = "bounded host blocks: size=" + std::to_string(size)
        + " count=" + std::to_string(count);
      allocation_tracking::run_allocation_test(nullptr, [&]() {
        for (int offset = 0; offset < count; offset += model_block_frames)
        {
          NAM_SAMPLE* chunk_input = input.data() + offset;
          NAM_SAMPLE* chunk_output = actual.data() + 1 + offset;
          bounded->process(&chunk_input, &chunk_output, std::min(model_block_frames, count - offset));
        }
      }, nullptr, allocations, deallocations, allocation_test_name.c_str());
      assert(actual.front() == (NAM_SAMPLE)123.0 && actual.back() == (NAM_SAMPLE)123.0);
      for (int i = 0; i < count; ++i)
      {
        assert(std::isfinite(actual[i + 1]));
        assert(std::abs(actual[i + 1] - expected[i]) < 1.0e-5);
      }
    }
  }
}

} // namespace test_container
