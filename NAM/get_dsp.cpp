#include <cmath>
#include <fstream>
#include <iostream>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>

#include "dsp.h"
#include "registry.h"
#include "json.hpp"
#include "get_dsp.h"
#include "model_config.h"
#include "container.h"

namespace nam
{
namespace
{

class CoreVersionSupportChecker : public IVersionSupportChecker
{
public:
  Supported support(const std::string& version) const override
  {
    static const std::regex semver_regex(R"(^\d+\.\d+\.\d+$)");
    if (!std::regex_match(version, semver_regex))
      return Supported::NO;

    const Version parsed = ParseVersion(version);
    const Version latest = ParseVersion(LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION);
    const Version latest_partial = ParseVersion(LATEST_PARTIALLY_SUPPORTED_NAM_FILE_VERSION);
    const Version earliest = ParseVersion(EARLIEST_SUPPORTED_NAM_FILE_VERSION);

    if (parsed < earliest)
      return Supported::NO;
    if (parsed.major != latest.major || latest_partial < parsed)
      return Supported::NO;
    if (latest < parsed)
      return Supported::PARTIAL;
    return Supported::YES;
  }
};

std::vector<std::shared_ptr<const IVersionSupportChecker>>& version_support_registry()
{
  static std::vector<std::shared_ptr<const IVersionSupportChecker>> registry{
    std::make_shared<CoreVersionSupportChecker>()};
  return registry;
}

std::mutex& version_support_registry_mutex()
{
  static std::mutex registry_mutex;
  return registry_mutex;
}

} // namespace

Version ParseVersion(const std::string& versionStr)
{
  // Split the version string into major, minor, and patch components
  std::stringstream ss(versionStr);
  std::string majorStr, minorStr, patchStr;
  std::getline(ss, majorStr, '.');
  std::getline(ss, minorStr, '.');
  std::getline(ss, patchStr);

  // Parse the components as integers and assign them to the version struct
  int major;
  int minor;
  int patch;
  try
  {
    major = std::stoi(majorStr);
    minor = std::stoi(minorStr);
    patch = std::stoi(patchStr);
  }
  catch (const std::invalid_argument&)
  {
    throw std::invalid_argument("Invalid version string: " + versionStr);
  }
  catch (const std::out_of_range&)
  {
    throw std::out_of_range("Version string out of range: " + versionStr);
  }

  // Validate the semver components
  if (major < 0 || minor < 0 || patch < 0)
  {
    throw std::invalid_argument("Negative version component: " + versionStr);
  }
  return Version(major, minor, patch);
}

void register_version_support_checker(std::shared_ptr<const IVersionSupportChecker> checker)
{
  if (!checker)
    throw std::invalid_argument("version support checker cannot be null");
  std::lock_guard<std::mutex> lock(version_support_registry_mutex());
  version_support_registry().push_back(std::move(checker));
}

Supported is_version_supported(const std::string version)
{
  std::lock_guard<std::mutex> lock(version_support_registry_mutex());
  Supported best_support = Supported::NO;
  for (const auto& checker : version_support_registry())
  {
    const auto candidate_support = checker->support(version);
    if (static_cast<int>(candidate_support) > static_cast<int>(best_support))
      best_support = candidate_support;
  }
  return best_support;
}

void verify_config_version(const std::string versionStr)
{
  const Supported support = is_version_supported(versionStr);
  if (support == Supported::NO)
  {
    std::stringstream ss;
    ss << "Model config is an unsupported version " << versionStr << ".";
    throw std::runtime_error(ss.str());
  }
  if (support == Supported::PARTIAL)
  {
    std::stringstream ss;
    std::cerr << "Model config is a partially-supported version " << versionStr << ". Continuing with partial support."
              << std::endl;
  }
}

std::vector<float> GetWeights(nlohmann::json const& j)
{
  auto it = j.find("weights");
  if (it != j.end())
  {
    return *it;
  }
  else
    throw std::runtime_error("Corrupted model file is missing weights.");
}

std::unique_ptr<DSP> get_dsp(const std::filesystem::path config_filename)
{
  return get_dsp(config_filename, PrewarmMode::PREWARM);
}

std::unique_ptr<DSP> get_dsp(const nlohmann::json& config)
{
  return get_dsp(config, PrewarmMode::PREWARM);
}

namespace
{

std::unique_ptr<DSP> get_dsp_selected(dspData& conf, PrewarmMode prewarm_mode,
                                    std::optional<double> slimmable_size);

void parse_dsp_data(const nlohmann::json& config, dspData& returnedConfig)
{
  returnedConfig.version = config["version"].get<std::string>();
  returnedConfig.architecture = config["architecture"].get<std::string>();
  returnedConfig.config = config["config"];
  returnedConfig.metadata = config.value("metadata", nlohmann::json());
  returnedConfig.weights = GetWeights(config);
  returnedConfig.expected_sample_rate = nam::get_sample_rate_from_nam_file(config);
}

} // anonymous namespace

std::unique_ptr<DSP> get_dsp(const std::filesystem::path config_filename, const PrewarmMode prewarm_mode)
{
  dspData temp;
  if (!std::filesystem::exists(config_filename))
    throw std::runtime_error("Config file doesn't exist!\n");
  std::ifstream i(config_filename);
  nlohmann::json j;
  i >> j;
  parse_dsp_data(j, temp);
  return get_dsp(temp, prewarm_mode);
}

std::unique_ptr<DSP> get_dsp(const nlohmann::json& config, const PrewarmMode prewarm_mode)
{
  dspData temp;
  parse_dsp_data(config, temp);
  return get_dsp(temp, prewarm_mode);
}

std::unique_ptr<DSP> get_dsp(const std::filesystem::path config_filename, const PrewarmMode prewarm_mode,
                            const double slimmable_size)
{
  std::ifstream input(config_filename);
  if (!input)
    throw std::runtime_error("Config file cannot be opened!");
  nlohmann::json config;
  input >> config;
  return get_dsp(config, prewarm_mode, slimmable_size);
}

std::unique_ptr<DSP> get_dsp(const nlohmann::json& config, const PrewarmMode prewarm_mode,
                            const double slimmable_size)
{
  dspData temp;
  parse_dsp_data(config, temp);
  return get_dsp_selected(temp, prewarm_mode, slimmable_size);
}

std::unique_ptr<DSP> get_dsp(const std::filesystem::path config_filename, dspData& returnedConfig)
{
  if (!std::filesystem::exists(config_filename))
    throw std::runtime_error("Config file doesn't exist!\n");
  std::ifstream i(config_filename);
  nlohmann::json j;
  i >> j;
  parse_dsp_data(j, returnedConfig);

  /*Copy to a new dsp_config object for get_dsp below,
   since not sure if weights actually get modified as being non-const references on some
   model constructors inside get_dsp(dsp_config& conf).
   We need to return unmodified version of dsp_config via returnedConfig.*/
  dspData conf = returnedConfig;

  return get_dsp(conf, PrewarmMode::PREWARM);
}

std::unique_ptr<DSP> get_dsp(const nlohmann::json& config, dspData& returnedConfig)
{
  parse_dsp_data(config, returnedConfig);

  /*Copy to a new dsp_config object for get_dsp below,
   since not sure if weights actually get modified as being non-const references on some
   model constructors inside get_dsp(dsp_config& conf).
   We need to return unmodified version of dsp_config via returnedConfig.*/
  dspData conf = returnedConfig;

  return get_dsp(conf, PrewarmMode::PREWARM);
}

// =============================================================================
// Unified construction path
// =============================================================================

std::unique_ptr<ModelConfig> parse_model_config_json(const std::string& architecture, const nlohmann::json& config,
                                                     double sample_rate)
{
  return ConfigParserRegistry::instance().parse(architecture, config, sample_rate);
}

namespace
{

void apply_metadata(DSP& dsp, const ModelMetadata& metadata)
{
  if (metadata.loudness.has_value())
    dsp.SetLoudness(metadata.loudness.value());
  if (metadata.input_level.has_value())
    dsp.SetInputLevel(metadata.input_level.value());
  if (metadata.output_level.has_value())
    dsp.SetOutputLevel(metadata.output_level.value());
}

} // anonymous namespace

std::unique_ptr<DSP> create_dsp(std::unique_ptr<ModelConfig> config, std::vector<float> weights,
                                const ModelMetadata& metadata, const bool prewarm)
{
  auto out = config->create(std::move(weights), metadata.sample_rate);
  apply_metadata(*out, metadata);
  if (prewarm)
    out->prewarm();
  return out;
}

// =============================================================================
// get_dsp(dspData&) — now uses unified path
// =============================================================================

std::unique_ptr<DSP> get_dsp(dspData& conf)
{
  return get_dsp(conf, PrewarmMode::PREWARM);
}

std::unique_ptr<DSP> get_dsp(dspData& conf, const PrewarmMode prewarm_mode)
{
  return get_dsp_selected(conf, prewarm_mode, std::nullopt);
}

namespace
{

std::unique_ptr<DSP> get_dsp_selected(dspData& conf, const PrewarmMode prewarm_mode,
                                    const std::optional<double> slimmable_size)
{
  verify_config_version(conf.version);

  // Extract metadata from JSON
  ModelMetadata metadata;
  metadata.version = conf.version;
  metadata.sample_rate = conf.expected_sample_rate;

  if (!conf.metadata.is_null())
  {
    auto extract = [&conf](const std::string& key) -> std::optional<double> {
      if (conf.metadata.find(key) != conf.metadata.end() && !conf.metadata[key].is_null())
        return conf.metadata[key].get<double>();
      return std::nullopt;
    };
    metadata.loudness = extract("loudness");
    metadata.input_level = extract("input_level_dbu");
    metadata.output_level = extract("output_level_dbu");
  }

  auto model_config = ConfigParserRegistry::instance().parse(conf.architecture, conf.config, conf.expected_sample_rate);
  if (slimmable_size)
  {
    if (!std::isfinite(*slimmable_size) || *slimmable_size < 0.0 || *slimmable_size > 1.0)
      throw std::runtime_error("Slimmable size must be finite and between zero and one");
    if (auto* container_config = dynamic_cast<container::ContainerConfig*>(model_config.get()))
      container_config->selected_size = slimmable_size;
  }
  auto out = create_dsp(std::move(model_config), std::move(conf.weights), metadata, false);
  if (slimmable_size)
  {
    if (auto* slimmable = dynamic_cast<SlimmableModel*>(out.get()))
      slimmable->SetSlimmableSize(*slimmable_size);
  }
  if (prewarm_mode == PrewarmMode::PREWARM)
    out->prewarm();
  return out;
}

} // anonymous namespace

double get_sample_rate_from_nam_file(const nlohmann::json& j)
{
  if (j.find("sample_rate") != j.end())
    return j["sample_rate"];
  else
    return -1.0;
}

}; // namespace nam
