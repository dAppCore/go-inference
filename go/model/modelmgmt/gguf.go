package modelmgmt

import (
	"cmp"
	"math"
	"regexp"
	"slices"
	"strconv"

	"github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
	"github.com/dappcore/go-inference/go/eval/profile"
	"github.com/dappcore/go-inference/go/model/gguf"
	coreio "github.com/dappcore/go-io/go"
)

// GGUFInfo re-exports inference.GGUFInfo so ml consumers can inspect GGUF
// metadata without importing a concrete runtime package.
type GGUFInfo = inference.GGUFInfo

// DiscoveredModel re-exports inference.DiscoveredModel for discovery results.
type DiscoveredModel = inference.DiscoveredModel

// ReadGGUFInfo reads GGUF header metadata from a model file or directory.
//
//	r := modelmgmt.ReadGGUFInfo("/models/gemma-3-1b.gguf")
//	if !r.OK { return r }
//	info := r.Value.(modelmgmt.GGUFInfo)
func ReadGGUFInfo(modelPath string) core.Result {
	return core.ResultOf(inference.ReadGGUFInfo(modelPath))
}

// DiscoverModels walks a directory and returns all loadable models found
// (both safetensors directories and standalone GGUF files).
//
//	models := modelmgmt.DiscoverModels("/Volumes/Data/lem/models")
//	// []DiscoveredModel{{Path, ModelType, QuantBits, Format}, ...}
func DiscoverModels(basePath string) []DiscoveredModel {
	return inference.DiscoverModels(basePath)
}

// GGML tensor data types.
const (
	ggmlTypeF32  = 0
	ggmlTypeF16  = 1
	ggmlTypeBF16 = 30
)

// hfModuleToGGUFTensorMap maps HuggingFace module names to GGUF tensor
// names. The mapping covers the standard transformer attention/MLP block
// (q/k/v/o projections, gate/up/down MLP) and is generic across every
// architecture MLXTensorToGGUF handles — it was previously named
// gemma3ModuleMap, which claimed a family-specific scope it never had.
var hfModuleToGGUFTensorMap = map[string]string{
	"self_attn.q_proj": "attn_q",
	"self_attn.k_proj": "attn_k",
	"self_attn.v_proj": "attn_v",
	"self_attn.o_proj": "attn_output",
	"mlp.gate_proj":    "ffn_gate",
	"mlp.up_proj":      "ffn_up",
	"mlp.down_proj":    "ffn_down",
}

var mlxLoraKeyRe = regexp.MustCompile(`^model\.layers\.(\d+)\.(.*?)\.(lora_[ab])$`)

// blkLayerRe extracts the layer number from a GGUF tensor name (e.g. "blk.5.").
// Compiled once at package init; recompiling per call dominates allocations.
var blkLayerRe = regexp.MustCompile(`blk\.(\d+)\.`)

// MLXTensorToGGUF converts an MLX LoRA tensor name to GGUF LoRA tensor name.
// Input:  "model.layers.0.self_attn.q_proj.lora_a"
// Output: "blk.0.attn_q.weight.lora_a"
func MLXTensorToGGUF(mlxName string) core.Result {
	m := mlxLoraKeyRe.FindStringSubmatch(mlxName)
	if m == nil {
		return core.Fail(core.E("modelmgmt.MLXTensorToGGUF", core.Sprintf("unrecognised MLX LoRA key: %s", mlxName), nil))
	}

	layerNum := m[1]
	module := m[2]
	loraSuffix := m[3]

	ggufModule, ok := hfModuleToGGUFTensorMap[module]
	if !ok {
		return core.Fail(core.E("modelmgmt.MLXTensorToGGUF", core.Sprintf("unknown module %q in %s", module, mlxName), nil))
	}

	return core.Ok("blk." + layerNum + "." + ggufModule + ".weight." + loraSuffix)
}

// SafetensorsDtypeToGGML maps safetensors dtype strings to GGML types.
func SafetensorsDtypeToGGML(dtype string) core.Result {
	switch dtype {
	case "F32":
		return core.Ok(uint32(ggmlTypeF32))
	case "F16":
		return core.Ok(uint32(ggmlTypeF16))
	case "BF16":
		return core.Ok(uint32(ggmlTypeBF16))
	default:
		return core.Fail(core.E("modelmgmt.SafetensorsDtypeToGGML", core.Sprintf("unsupported dtype %q for GGUF", dtype), nil))
	}
}

// ConvertMLXtoGGUFLoRA converts an MLX LoRA adapter to GGUF LoRA format.
func ConvertMLXtoGGUFLoRA(safetensorsPath, configPath, outputPath, architecture string) core.Result {
	cfgData, err := coreio.Local.Read(configPath)
	if err != nil {
		return core.Fail(core.E("modelmgmt.ConvertMLXtoGGUFLoRA", "read config", err))
	}

	var mlxConfig struct {
		LoraParameters struct {
			Rank  int     `json:"rank"`
			Scale float64 `json:"scale"`
		} `json:"lora_parameters"`
	}
	if r := core.JSONUnmarshalString(cfgData, &mlxConfig); !r.OK {
		return core.Fail(core.E("modelmgmt.ConvertMLXtoGGUFLoRA", "parse config", r.Value.(error)))
	}

	rank := mlxConfig.LoraParameters.Rank
	if rank == 0 {
		rank = 8
	}
	scale := mlxConfig.LoraParameters.Scale
	if scale == 0 {
		scale = 20.0
	}
	loraAlpha := float32(math.Round(scale * float64(rank)))

	safetensorsResult := ReadSafetensors(safetensorsPath)
	if !safetensorsResult.OK {
		return core.Fail(core.E("modelmgmt.ConvertMLXtoGGUFLoRA", "read safetensors", safetensorsResult.Value.(error)))
	}
	loaded := safetensorsResult.Value.(SafetensorsData)
	tensors := loaded.Tensors
	tensorData := loaded.Data
	core.Print(nil, "loaded %d tensors from %s", len(tensors), safetensorsPath)

	ggufTensors := make([]gguf.Tensor, 0, len(tensors))
	for mlxKey, info := range tensors {
		ggufNameResult := MLXTensorToGGUF(mlxKey)
		if !ggufNameResult.OK {
			return ggufNameResult
		}
		ggufName := ggufNameResult.String()

		ggmlTypeResult := SafetensorsDtypeToGGML(info.Dtype)
		if !ggmlTypeResult.OK {
			return core.Fail(core.E("modelmgmt.ConvertMLXtoGGUFLoRA", core.Sprintf("tensor %s", mlxKey), ggmlTypeResult.Value.(error)))
		}
		ggmlType := ggmlTypeResult.Value.(uint32)

		data := GetTensorData(info, tensorData)

		if len(info.Shape) == 2 {
			rows, cols := info.Shape[0], info.Shape[1]
			switch info.Dtype {
			case "F32":
				data = TransposeFloat32(data, rows, cols)
			case "F16":
				data = TransposeFloat16(data, rows, cols)
			case "BF16":
				data = TransposeBFloat16(data, rows, cols)
			}
			ggufTensors = append(ggufTensors, gguf.Tensor{
				Name:  ggufName,
				Shape: []uint64{uint64(rows), uint64(cols)},
				Type:  ggmlType,
				Data:  data,
			})
		} else {
			dims := make([]uint64, len(info.Shape))
			for i, s := range info.Shape {
				dims[i] = uint64(s)
			}
			ggufTensors = append(ggufTensors, gguf.Tensor{
				Name:  ggufName,
				Shape: dims,
				Type:  ggmlType,
				Data:  data,
			})
		}
	}

	slices.SortFunc(ggufTensors, func(a, b gguf.Tensor) int {
		return cmp.Compare(a.Name, b.Name)
	})

	metadata := []gguf.MetadataEntry{
		{Key: "general.type", ValueType: gguf.ValueTypeString, Value: "adapter"},
		{Key: "general.architecture", ValueType: gguf.ValueTypeString, Value: architecture},
		{Key: "adapter.type", ValueType: gguf.ValueTypeString, Value: "lora"},
		{Key: "adapter.lora.alpha", ValueType: gguf.ValueTypeFloat32, Value: loraAlpha},
	}

	// The gguf package's writer produces the same wire bytes the private
	// writer here used to: identical header, offset scheme (32-byte
	// alignment) and trailing data-section padding.
	if err := gguf.WriteFile(outputPath, metadata, ggufTensors); err != nil {
		return core.Fail(core.E("modelmgmt.ConvertMLXtoGGUFLoRA", "write GGUF", err))
	}

	core.Print(nil, "wrote GGUF LoRA: %s (%d tensors, alpha=%.0f)", outputPath, len(ggufTensors), loraAlpha)
	return core.Ok(nil)
}

// DetectArchFromConfig infers a model's architecture from a base model's
// config.json (model_type, falling back to architectures[0]). It is not for
// adapter_config.json: a PEFT/LoRA adapter config carries only the adapter's
// own hyperparameters (rank, alpha, target modules), never the base model's
// architecture — pass the base model's own config.json. Resolution runs
// through the shared eval/profile registry (the loader's single source of
// truth for architecture identification) rather than a second, driftable
// copy. Returns an explicit error when configPath can't be read or parsed,
// or when the config carries neither signal.
func DetectArchFromConfig(configPath string) core.Result {
	data, err := coreio.Local.Read(configPath)
	if err != nil {
		return core.Fail(core.E("modelmgmt.DetectArchFromConfig", core.Sprintf("read %s", configPath), err))
	}
	var cfg struct {
		ModelType     string   `json:"model_type"`
		Architectures []string `json:"architectures"`
	}
	if r := core.JSONUnmarshalString(data, &cfg); !r.OK {
		return core.Fail(core.E("modelmgmt.DetectArchFromConfig", core.Sprintf("parse %s", configPath), r.Value.(error)))
	}
	if len(cfg.Architectures) > 0 {
		if arch := profile.ArchitectureFromTransformersName(cfg.Architectures[0]); arch != "" {
			return core.Ok(arch)
		}
	}
	if cfg.ModelType != "" {
		return core.Ok(profile.NormalizeArchitecture(cfg.ModelType))
	}
	return core.Fail(core.E("modelmgmt.DetectArchFromConfig", core.Sprintf("no model_type or architectures in %s", configPath), nil))
}

// ArchitectureGGUFMap maps model tags to GGUF architecture names.
//
// Qwen 3.5/3.6 (model_type qwen3_5 / qwen3_6) has no entry: this repo carries
// no GGUF writer for the hybrid linear-attention family (nothing analogous to
// gemma4_metadata.go under model/gguf/), so there is no verified
// general.architecture string to map to. ModelTagToGGUFArch returns an
// explicit error for unmapped tags rather than guessing one.
var ArchitectureGGUFMap = map[string]string{
	"gemma-3-1b":      "gemma3",
	"gemma-3-4b":      "gemma3",
	"gemma-3-12b":     "gemma3",
	"gemma-3-27b":     "gemma3",
	"gemma-4-e2b":     "gemma4",
	"gemma-4-12b":     "gemma4",
	"gemma-4-26b-a4b": "gemma4",
	"gemma-4-31b":     "gemma4",
}

// ModelTagToGGUFArch returns the GGUF architecture for a known model tag, or
// an explicit error when the tag has no registered mapping.
func ModelTagToGGUFArch(modelTag string) core.Result {
	if arch, ok := ArchitectureGGUFMap[modelTag]; ok {
		return core.Ok(arch)
	}
	return core.Fail(core.E("modelmgmt.ModelTagToGGUFArch", core.Sprintf("no known GGUF architecture for model tag %q", modelTag), nil))
}

// GGUFModelBlobPath returns the path to the GGUF model blob in Ollama's store.
func GGUFModelBlobPath(ollamaModelsDir, modelName string) core.Result {
	parts := core.SplitN(modelName, ":", 2)
	family := parts[0]
	tag := "latest"
	if len(parts) > 1 {
		tag = parts[1]
	}

	manifestPath := core.Sprintf("%s/manifests/registry.ollama.ai/library/%s/%s", ollamaModelsDir, family, tag)
	data, err := coreio.Local.Read(manifestPath)
	if err != nil {
		return core.Fail(core.E("modelmgmt.GGUFModelBlobPath", core.Sprintf("read manifest %s", manifestPath), err))
	}

	var manifest struct {
		Layers []struct {
			MediaType string `json:"mediaType"`
			Digest    string `json:"digest"`
		} `json:"layers"`
	}
	if r := core.JSONUnmarshalString(data, &manifest); !r.OK {
		return core.Fail(core.E("modelmgmt.GGUFModelBlobPath", "parse manifest", r.Value.(error)))
	}

	for _, layer := range manifest.Layers {
		if layer.MediaType == "application/vnd.ollama.image.model" {
			blobName := core.Replace(layer.Digest, ":", "-")
			return core.Ok(core.Sprintf("%s/blobs/%s", ollamaModelsDir, blobName))
		}
	}

	return core.Fail(core.E("modelmgmt.GGUFModelBlobPath", core.Sprintf("no model layer found in manifest for %s", modelName), nil))
}

// ParseLayerFromTensorName extracts the layer number from a GGUF tensor name.
func ParseLayerFromTensorName(name string) core.Result {
	m := blkLayerRe.FindStringSubmatch(name)
	if m == nil {
		return core.Fail(core.E("modelmgmt.ParseLayerFromTensorName", core.Sprintf("no layer number in %s", name), nil))
	}
	return core.ResultOf(strconv.Atoi(m[1]))
}
