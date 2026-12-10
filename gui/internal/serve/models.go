// SPDX-Licence-Identifier: EUPL-1.2

package serve

import (
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
)

// Model is a discoverable model the tray's picker offers. A serve daemon can be
// spawned against any of these via `lem serve --model <Path>`.
type Model struct {
	Name  string `json:"name"`  // "org/name" for a Hugging Face snapshot, else the directory's name
	Path  string `json:"path"`  // absolute path to the model directory
	Type  string `json:"type"`  // architecture from config.json (e.g. "gemma4"), "" when unknown
	Quant int    `json:"quant"` // quantisation bits (0 when unquantised/unknown)
}

// DiscoverModels walks baseDir for loadable safetensors model directories using
// go-inference's own discovery idiom — a directory with config.json and at least
// one .safetensors file — and returns them for the picker. An empty baseDir
// yields nil; an unreadable one yields the models it could probe (none).
//
//	for _, m := range serve.DiscoverModels(serve.DefaultModelsDir()) {
//	    menu.Add(m.Name).OnClick(func() { svc.Start(m.Path, "", "") })
//	}
func DiscoverModels(baseDir string) []Model {
	if baseDir == "" {
		return nil
	}
	var models []Model
	for dm := range inference.Discover(baseDir) {
		models = append(models, Model{
			Name:  ModelName(dm.Path),
			Path:  dm.Path,
			Type:  dm.ModelType,
			Quant: dm.QuantBits,
		})
	}
	return models
}

// DiscoverAll is DiscoverModels over several roots (the lem model store and
// the Hugging Face cache), for the picker: one entry per name, sorted, and
// without the MTP drafters (the "-assistant" pairs lem arms by itself, which
// aren't chat models).
//
//	models := serve.DiscoverAll(serve.DefaultModelsDir(), serve.HubCacheDir())
func DiscoverAll(dirs ...string) []Model {
	seen := map[string]bool{}
	out := []Model{}
	for _, dir := range dirs {
		for _, m := range DiscoverModels(dir) {
			if seen[m.Name] || core.Contains(core.Lower(m.Name), "assistant") {
				continue
			}
			seen[m.Name] = true
			out = append(out, m)
		}
	}
	core.SliceSortFunc(out, func(a, b Model) bool { return core.Lower(a.Name) < core.Lower(b.Name) })
	return out
}

// ModelName is how the picker shows a model directory: a Hugging Face
// snapshot (…/models--mlx-community--gemma-4-e4b-it-4bit/snapshots/<hash>) by
// its repo id, anything else by its folder name.
//
//	ModelName(".../models--google--gemma-3-4b-it/snapshots/ab12") // "google/gemma-3-4b-it"
func ModelName(path string) string {
	if path == "" {
		return ""
	}
	parts := core.Split(core.PathToSlash(path), "/")
	for i := len(parts) - 1; i >= 2; i-- {
		if parts[i-1] == "snapshots" && core.HasPrefix(parts[i-2], "models--") {
			return core.Replace(core.TrimPrefix(parts[i-2], "models--"), "--", "/")
		}
	}
	return core.PathBase(path)
}

// HubCacheDir is where Hugging Face keeps downloaded models: $HF_HUB_CACHE,
// else $HF_HOME/hub, else ~/.cache/huggingface/hub (mlx-lm and huggingface-cli
// put them there, so the picker finds them without being told).
func HubCacheDir() string {
	if dir := core.Env("HF_HUB_CACHE"); dir != "" {
		return dir
	}
	if home := core.Env("HF_HOME"); home != "" {
		return core.PathJoin(home, "hub")
	}
	return core.PathJoin(core.Env("HOME"), ".cache", "huggingface", "hub")
}

// DefaultModelsDir is ~/Lethean/lem/models — the model store the daemon downloads
// into and its hot-swap reload endpoint binds against, and so the tray's default
// discovery root.
func DefaultModelsDir() string {
	return core.PathJoin(core.Env("HOME"), "Lethean", "lem", "models")
}
