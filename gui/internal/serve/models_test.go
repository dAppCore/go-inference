// SPDX-Licence-Identifier: EUPL-1.2

package serve

import (
	core "github.com/dappcore/go"
)

// fakeModelTree writes a discoverable model (config.json + one .safetensors)
// named name under a fresh temp root, and returns that root for discovery.
func fakeModelTree(t *core.T, name, configJSON string) string {
	root := t.TempDir()
	dir := core.PathJoin(root, name)
	if r := core.MkdirAll(dir, 0o755); !r.OK {
		t.Fatal("mkdir model dir: " + r.Error())
	}
	if r := core.WriteFile(core.PathJoin(dir, "config.json"), []byte(configJSON), 0o644); !r.OK {
		t.Fatal("write config.json: " + r.Error())
	}
	if r := core.WriteFile(core.PathJoin(dir, "model.safetensors"), []byte("weights"), 0o644); !r.OK {
		t.Fatal("write safetensors: " + r.Error())
	}
	return root
}

func TestModels_DiscoverModels_Good(t *core.T) {
	root := fakeModelTree(t, "gemma-4-e2b-it-4bit", `{"model_type":"gemma3","quantization":{"bits":4,"group_size":64}}`)

	models := DiscoverModels(root)

	core.AssertLen(t, models, 1)
	core.AssertEqual(t, "gemma-4-e2b-it-4bit", models[0].Name)
	core.AssertEqual(t, "gemma3", models[0].Type)
	core.AssertEqual(t, 4, models[0].Quant)
	core.AssertContains(t, models[0].Path, "gemma-4-e2b-it-4bit")
}

func TestModels_DiscoverModels_Bad(t *core.T) {
	models := DiscoverModels("")

	core.AssertLen(t, models, 0)
}

func TestModels_DiscoverModels_Ugly(t *core.T) {
	// A directory with no config.json is not a model — the walk finds nothing.
	root := t.TempDir()
	if r := core.WriteFile(core.PathJoin(root, "README.md"), []byte("not a model"), 0o644); !r.OK {
		t.Fatal("write junk: " + r.Error())
	}

	models := DiscoverModels(root)

	core.AssertLen(t, models, 0)
}

func TestModels_DefaultModelsDir_Good(t *core.T) {
	dir := DefaultModelsDir()

	core.AssertTrue(t, core.HasSuffix(dir, "Lethean/lem/models"))
}

func TestModels_DefaultModelsDir_Bad(t *core.T) {
	dir := DefaultModelsDir()

	core.AssertContains(t, dir, "Lethean")
}

func TestModels_DefaultModelsDir_Ugly(t *core.T) {
	// Deterministic — repeated calls agree.
	core.AssertEqual(t, DefaultModelsDir(), DefaultModelsDir())
}

func TestModels_DiscoverAll_Good(t *core.T) {
	hub := fakeModelTree(t, "models--mlx-community--gemma-4-e4b-it-4bit/snapshots/475b9088", `{"model_type":"gemma4"}`)
	store := fakeModelTree(t, "my-finetune", `{"model_type":"gemma4"}`)

	models := DiscoverAll(store, hub)

	core.AssertLen(t, models, 2)
	core.AssertEqual(t, "mlx-community/gemma-4-e4b-it-4bit", models[0].Name) // a snapshot shows by its repo id, sorted
	core.AssertEqual(t, "my-finetune", models[1].Name)
}

func TestModels_DiscoverAll_Bad(t *core.T) {
	// The MTP drafters lem pairs by itself aren't offered as chat models.
	hub := fakeModelTree(t, "models--mlx-community--gemma-4-e4b-it-assistant-bf16/snapshots/844e", `{"model_type":"gemma4"}`)

	core.AssertLen(t, DiscoverAll(hub, ""), 0)
}

func TestModels_DiscoverAll_Ugly(t *core.T) {
	// The same model in two roots is offered once, from the first root.
	first := fakeModelTree(t, "gemma", `{}`)
	second := fakeModelTree(t, "gemma", `{}`)

	models := DiscoverAll(first, second)

	core.AssertLen(t, models, 1)
	core.AssertContains(t, models[0].Path, first)
}

func TestModels_HubCacheDir_Good(t *core.T) {
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	core.AssertTrue(t, core.HasSuffix(core.PathToSlash(HubCacheDir()), ".cache/huggingface/hub"))
}

func TestModels_HubCacheDir_Ugly(t *core.T) {
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "/data/hf")
	core.AssertEqual(t, core.PathJoin("/data/hf", "hub"), HubCacheDir())
	t.Setenv("HF_HUB_CACHE", "/elsewhere")
	core.AssertEqual(t, "/elsewhere", HubCacheDir())
}

func TestModels_ModelName_Good(t *core.T) {
	core.AssertEqual(t, "mlx-community/gemma-4-e4b-it-4bit", ModelName("/hub/models--mlx-community--gemma-4-e4b-it-4bit/snapshots/475b9088"))
}

func TestModels_ModelName_Bad(t *core.T) {
	core.AssertEqual(t, "", ModelName("")) // nothing serving
}

func TestModels_ModelName_Ugly(t *core.T) {
	// Not a hub snapshot: the folder's own name, trailing slash or not.
	core.AssertEqual(t, "my-finetune", ModelName("/models/my-finetune"))
	core.AssertEqual(t, "475b9088", ModelName("/hub/snapshots/475b9088"))
}
