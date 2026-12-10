// SPDX-Licence-Identifier: EUPL-1.2

// Package builtin registers the model-profile factories the root ROCm package
// enables by default.
package builtin

import (
	"github.com/dappcore/go-inference/go/engine/hip/model"
	"github.com/dappcore/go-inference/go/engine/hip/model/architecture"
	_ "github.com/dappcore/go-inference/go/engine/hip/model/gemma4" // registers Gemma-4 before the generic fallback
)

func init() {
	model.RegisterProfileFactory(architecture.ProfileFactory{})
}
