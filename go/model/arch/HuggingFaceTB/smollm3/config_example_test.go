// SPDX-Licence-Identifier: EUPL-1.2

package smollm3

import core "github.com/dappcore/go"

func ExampleConfig_Arch() {
	a, _ := (&Config{ModelType: "smollm3", HiddenSize: 8, IntermediateSize: 16, NumHiddenLayers: 4, NumAttentionHeads: 2, NumKeyValueHeads: 1, VocabSize: 16, NoRopeLayerInterval: 4}).Arch()
	core.Println(a.Layer[0].DisableRotary, a.Layer[3].DisableRotary)
	// Output: true false
}

func ExampleConfig_InferFromWeights() {
	cfg := Config{HiddenSize: 8}
	cfg.InferFromWeights(nil) // no-op: SmolLM3 declares every dim in config.json
	core.Println(cfg.HiddenSize)
	// Output: 8
}
