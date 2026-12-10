// SPDX-Licence-Identifier: EUPL-1.2

package openai

import (
	"strings"

	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
)

func ExampleDecodeRequest() {
	body := strings.NewReader(`{"model":"qwen","messages":[{"role":"user","content":"hi"}]}`)

	req, err := DecodeRequest(body)
	if err != nil {
		core.Println(err)
		return
	}

	core.Println(req.Model)
	core.Println(len(req.Messages))
	// Output:
	// qwen
	// 1
}

func ExampleValidateRequest() {
	req := ChatCompletionRequest{Model: "qwen", Messages: []ChatMessage{{Role: "user", Content: "hi"}}}

	err := ValidateRequest(req)

	core.Println(err)
	// Output:
	// <nil>
}

func ExampleGenerateOptions() {
	req := ChatCompletionRequest{Model: "qwen", Messages: []ChatMessage{{Role: "user", Content: "hi"}}}

	opts, err := GenerateOptions(req)
	if err != nil {
		core.Println(err)
		return
	}

	cfg := inference.ApplyGenerateOpts(opts)
	// An omitted temperature stays unset (flag false, zero value) so the
	// model's declared generation_config default wins downstream.
	core.Println(cfg.Temperature, cfg.TemperatureSet)
	// Output:
	// 0 false
}

func ExampleNormalizeStopSequences() {
	stops, err := NormalizeStopSequences(StopList{" END ", "STOP"})
	if err != nil {
		core.Println(err)
		return
	}

	core.Println(stops[0], stops[1])
	// Output:
	// END STOP
}
